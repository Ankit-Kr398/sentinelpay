-- Atomically: claim the transaction, read PRIOR events, then record this one.
-- Feature rules are defined in ml/feature_pipeline.py; tests/test_parity.py checks them.
--
-- KEYS[1] txs  ZSET  tx_id -> event timestamp
-- KEYS[2] data HASH  tx_id -> "amount|device" (device empty if missing)
--                     amounts are whole millionths (see ml/feature_pipeline.py)
-- KEYS[3] agg  HASH  sum, n over the user's whole history
-- KEYS[4] idempotency lock
-- ARGV: ts (integer seconds), tx_id, amount, device, lock_ttl, history_ttl
local ts, tx_id = tonumber(ARGV[1]), ARGV[2]

if not redis.call('SET', KEYS[4], 'pending', 'NX', 'EX', ARGV[5]) then
  return {'DUP'}
end
-- The lock is short-lived, so also never count a recorded transaction twice.
if redis.call('HEXISTS', KEYS[2], tx_id) == 1 then
  return {'DUP'}
end

local before = '(' .. ARGV[1]  -- exclusive: same-timestamp events are not "prior"
local c5 = redis.call('ZCOUNT', KEYS[1], ts - 300, before)
local c1h, spend, devices, seen = 0, 0, 0, {}
local window = redis.call('ZRANGEBYSCORE', KEYS[1], ts - 86400, before, 'WITHSCORES')
for i = 1, #window, 2 do
  local row = redis.call('HGET', KEYS[2], window[i])
  local amount, device = string.match(row, '^([^|]*)|(.*)$')
  if tonumber(window[i + 1]) >= ts - 3600 then
    c1h = c1h + 1
    spend = spend + tonumber(amount)
  end
  if device ~= '' and not seen[device] then
    seen[device] = true
    devices = devices + 1
  end
end
local last = redis.call('ZREVRANGEBYSCORE', KEYS[1], before, '-inf', 'WITHSCORES', 'LIMIT', 0, 1)
local agg = redis.call('HMGET', KEYS[3], 'sum', 'n')

-- Now record the current event.
redis.call('ZADD', KEYS[1], ts, tx_id)
redis.call('HSET', KEYS[2], tx_id, ARGV[3] .. '|' .. ARGV[4])
redis.call('HINCRBY', KEYS[3], 'sum', ARGV[3])
redis.call('HINCRBY', KEYS[3], 'n', 1)

-- Prune events older than 25h, but always keep the latest earlier one
-- (needed for seconds_since_last_tx after a long gap).
local cutoff = ts - 90000
if last[2] then
  cutoff = math.min(cutoff, tonumber(last[2]))
end
local old = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', '(' .. cutoff)
for _, id in ipairs(old) do
  redis.call('ZREM', KEYS[1], id)
  redis.call('HDEL', KEYS[2], id)
end
for i = 1, 3 do
  redis.call('EXPIRE', KEYS[i], ARGV[6])
end

-- Strings, because Redis truncates Lua numbers to integers in replies.
return {'OK', c5, c1h, string.format('%.0f', spend), devices,
        last[2] or '', agg[1] or '', agg[2] or ''}
