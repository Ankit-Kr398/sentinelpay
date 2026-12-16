"""Moves audit records from the Redis Stream into PostgreSQL.

Run: python -m worker.audit_worker

A record leaves the stream only after Postgres has committed it. If this process dies,
its unacknowledged records are claimed again after CLAIM_IDLE_MS and retried, and
ON CONFLICT DO NOTHING makes a retry harmless.
"""
import json
import logging
import os
import signal
import socket
import time

from redis import Redis
from redis.exceptions import RedisError, ResponseError
from sqlalchemy.exc import InterfaceError, OperationalError, SQLAlchemyError

from app.core.config import redis_url
from app.services import audit_service

log = logging.getLogger("audit-worker")
GROUP = "audit-workers"


class AuditWorker:
    def __init__(self, redis: Redis, session_factory, stream=audit_service.DEFAULT_STREAM,
                 consumer=None, batch=100, claim_idle_ms=30_000):
        """redis must be created with decode_responses=True."""
        self.redis, self.sessions = redis, session_factory
        self.stream, self.dead_stream = stream, f"{stream}:dead"
        self.consumer = consumer or f"{socket.gethostname()}-{os.getpid()}"
        self.batch, self.claim_idle_ms = batch, claim_idle_ms
        try:
            redis.xgroup_create(stream, GROUP, id="0", mkstream=True)
        except ResponseError as error:
            if "BUSYGROUP" not in str(error):
                raise

    def run_once(self, block_ms: int = 2000) -> int:
        """Handle one batch. Returns how many records were looked at."""
        entries = self._reclaim()
        if not entries:
            reply = self.redis.xreadgroup(GROUP, self.consumer, {self.stream: ">"},
                                          count=self.batch, block=block_ms or None)
            entries = reply[0][1] if reply else []
        if entries:
            self._process(entries)
        return len(entries)

    def _reclaim(self):
        """Records read earlier by a consumer that never acknowledged them (e.g. it crashed)."""
        result = self.redis.xautoclaim(self.stream, GROUP, self.consumer,
                                       min_idle_time=self.claim_idle_ms, start_id="0-0",
                                       count=self.batch)
        return result[1]

    def _process(self, entries):
        good = []
        for entry_id, fields in entries:
            try:
                good.append((entry_id, audit_service.to_row(json.loads(fields["data"]))))
            except Exception as error:  # malformed record: set it aside, do not block the rest
                self._dead_letter(entry_id, fields, error)
        if not good:
            return
        try:
            audit_service.insert_rows(self.sessions, [row for _, row in good])
            self._ack([entry_id for entry_id, _ in good])
        except (OperationalError, InterfaceError):
            log.warning("Postgres unavailable; %d records stay pending and will be retried", len(good))
        except SQLAlchemyError:
            self._store_one_by_one(good)  # find the bad record(s) without losing the others

    def _store_one_by_one(self, good):
        for entry_id, row in good:
            try:
                audit_service.insert_rows(self.sessions, [row])
                self._ack([entry_id])
            except (OperationalError, InterfaceError):
                log.warning("Postgres unavailable; record %s stays pending", entry_id)
            except SQLAlchemyError as error:
                self._dead_letter(entry_id, {"data": json.dumps(row, default=str)}, error)

    def _ack(self, ids):
        pipe = self.redis.pipeline(transaction=False)
        pipe.xack(self.stream, GROUP, *ids)
        pipe.xdel(self.stream, *ids)  # XACK alone leaves the entry in the stream forever
        pipe.execute()

    def _dead_letter(self, entry_id, fields, error):
        log.error("Setting aside record %s: %s", entry_id, error)
        self.redis.xadd(self.dead_stream, {"original_id": entry_id, "error": str(error)[:500],
                                           "data": (fields or {}).get("data", "")},
                        maxlen=10_000, approximate=True)
        self._ack([entry_id])


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from app.db.session import SessionLocal  # imported late: needs the database settings

    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    redis = Redis.from_url(redis_url(), decode_responses=True, socket_timeout=15)
    worker = None
    log.info("Audit worker started")
    while not stopping:
        try:
            worker = worker or AuditWorker(
                redis, SessionLocal, claim_idle_ms=int(os.getenv("AUDIT_CLAIM_IDLE_MS", "30000")))
            count = worker.run_once()
            if count:
                log.info("Processed %d records", count)
        except RedisError as error:
            log.warning("Redis problem (%s); retrying", error)
            time.sleep(2)
    log.info("Audit worker stopped")


if __name__ == "__main__":
    main()
