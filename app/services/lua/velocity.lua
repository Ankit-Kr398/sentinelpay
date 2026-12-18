-- Atomically: claim the transaction, read PRIOR events, then record this one.
-- Feature rules are defined in ml/feature_pipeline.py; tests/test_parity.py checks them.
--
-- Every lookup is O(log n), however many payments one customer has made.
-- Amounts are whole millionths (see ml/feature_pipeline.py).
--
-- KEYS[1] txs   ZSET  tx_id  -> event timestamp
-- KEYS[2] cum   HASH  ts     -> total amount of ALL events up to and including that timestamp
--                     (so a window's spend is the difference of two totals: no scanning)
-- KEYS[3] agg   HASH  sum, n (whole history), base (total of the events already pruned)
-- KEYS[4] devl  ZSET  device -> last timestamp seen
-- KEYS[5] devp  ZSET  device -> the timestamp seen just before that one
-- KEYS[6] idempotency lock
-- ARGV: ts (integer seconds), tx_id, amount (integer), device, lock_ttl, history_ttl
local ts, tx_id, device = tonumber(ARGV[1]), ARGV[2], ARGV[4]
local amount = tonumber(ARGV[3])
local function fmt(x) return string.format('%.0f', x) end

if not redis.call('SET', KEYS[6], 'pending', 'NX', 'EX', ARGV[5]) then
  return {'DUP'}
end
-- The lock is short-lived, so also never count a recorded transaction twice.
if redis.call('ZSCORE', KEYS[1], tx_id) then
  return {'DUP'}
end

local before = '(' .. fmt(ts)  -- exclusive: same-timestamp events are not "prior"
local c5 = redis.call('ZCOUNT', KEYS[1], fmt(ts - 300), before)
local c1h = redis.call('ZCOUNT', KEYS[1], fmt(ts - 3600), before)
local base = tonumber(redis.call('HGET', KEYS[3], 'base')) or 0

-- Total amount of the events strictly before x, and the timestamp of the latest of them.
local function total_before(x)
  local e = redis.call('ZREVRANGEBYSCORE', KEYS[1], '(' .. fmt(x), '-inf', 'WITHSCORES', 'LIMIT', 0, 1)
  if #e == 0 then return base, nil end
  return tonumber(redis.call('HGET', KEYS[2], fmt(tonumber(e[2])))), tonumber(e[2])
end
local total_now, last = total_before(ts)
local total_hour_ago = total_before(ts - 3600)
local spend = total_now - total_hour_ago

-- Distinct devices with an event in [ts - 24h, ts): those last seen in the window, plus
-- devices last seen at exactly ts whose previous sighting was in the window.
local devices = redis.call('ZCOUNT', KEYS[4], fmt(ts - 86400), before)
for _, d in ipairs(redis.call('ZRANGEBYSCORE', KEYS[4], fmt(ts), fmt(ts))) do
  local previous = redis.call('ZSCORE', KEYS[5], d)
  if previous and tonumber(previous) >= ts - 86400 then
    devices = devices + 1
  end
end
local agg = redis.call('HMGET', KEYS[3], 'sum', 'n')
local sum_before = tonumber(agg[1]) or 0

-- Now record the current event.
redis.call('ZADD', KEYS[1], ts, tx_id)
redis.call('HSET', KEYS[2], fmt(ts), fmt(sum_before + amount))
redis.call('HINCRBY', KEYS[3], 'sum', ARGV[3])
redis.call('HINCRBY', KEYS[3], 'n', 1)
if device ~= '' then
  local seen = redis.call('ZSCORE', KEYS[4], device)
  if not seen then
    redis.call('ZADD', KEYS[4], ts, device)
  elseif tonumber(seen) < ts then
    redis.call('ZADD', KEYS[5], seen, device)
    redis.call('ZADD', KEYS[4], ts, device)
  end
end

-- Prune events older than 25h, but always keep the latest earlier one
-- (needed for seconds_since_last_tx after a long gap). `base` remembers what was removed.
local cutoff = ts - 90000
if last then
  cutoff = math.min(cutoff, last)
end
local old = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', '(' .. fmt(cutoff), 'WITHSCORES')
if #old > 0 then
  redis.call('HSET', KEYS[3], 'base', redis.call('HGET', KEYS[2], fmt(tonumber(old[#old]))))
  for i = 1, #old, 2 do
    redis.call('ZREM', KEYS[1], old[i])
    redis.call('HDEL', KEYS[2], fmt(tonumber(old[i + 1])))
  end
end
redis.call('ZREMRANGEBYSCORE', KEYS[4], '-inf', '(' .. fmt(ts - 90000))
redis.call('ZREMRANGEBYSCORE', KEYS[5], '-inf', '(' .. fmt(ts - 90000))
for i = 1, 5 do
  redis.call('EXPIRE', KEYS[i], ARGV[6])
end

-- Strings, because Redis truncates Lua numbers to integers in replies.
return {'OK', c5, c1h, fmt(spend), devices, last and fmt(last) or '', agg[1] or '', agg[2] or ''}
