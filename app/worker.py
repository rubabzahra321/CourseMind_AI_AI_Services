
import logging
import os
import signal
import socket
import time

import httpx

from app.core.config import settings
from app.repositories import job_repository
from app.repositories.health_repository import update_worker_heartbeat
from app.services import processing_service

log = logging.getLogger("worker")
running = True

TRANSIENT_BACKOFF_INITIAL_SECONDS = 3.0
TRANSIENT_BACKOFF_MAX_SECONDS = 60.0
_TRANSIENT_NETWORK_ERRORS = (httpx.ConnectError, httpx.TimeoutException)


def _stop(*_):
    global running
    running = False


def _recover_stale_jobs_with_backoff() -> bool:
    """Recover stale jobs at startup, retrying transient network errors with backoff."""
    delay = TRANSIENT_BACKOFF_INITIAL_SECONDS
    while running:
        try:
            processing_service.recover_stale_jobs()
            return True
        except _TRANSIENT_NETWORK_ERRORS as exc:
            log.warning(
                "Transient network error during startup stale-job recovery: %s; retrying in %.1fs",
                exc,
                delay,
            )
            time.sleep(delay)
            delay = min(delay * 2, TRANSIENT_BACKOFF_MAX_SECONDS)
    return False


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    worker_id = f"{socket.gethostname()}-{os.getpid()}"
    log.info("worker %s started", worker_id)

    if not _recover_stale_jobs_with_backoff():
        log.info("worker stopped")
        return

    last_sweep = time.monotonic()
    last_heartbeat = 0
    network_backoff = TRANSIENT_BACKOFF_INITIAL_SECONDS

    while running:
        if time.monotonic() - last_heartbeat >= 15:
            try:
                update_worker_heartbeat(worker_id)
                last_heartbeat = time.monotonic()
            except _TRANSIENT_NETWORK_ERRORS as exc:
                log.warning("Transient network error updating worker heartbeat: %s", exc)
            except Exception:
                log.exception("Could not update worker heartbeat")

        try:
            if time.monotonic() - last_sweep > 60:
                processing_service.recover_stale_jobs()
                last_sweep = time.monotonic()

            job = job_repository.claim_next(worker_id)

        except _TRANSIENT_NETWORK_ERRORS as exc:
            log.warning(
                "Transient network error reaching database: %s; retrying in %.1fs",
                exc,
                network_backoff,
            )
            time.sleep(network_backoff)
            network_backoff = min(network_backoff * 2, TRANSIENT_BACKOFF_MAX_SECONDS)
            continue

        except Exception:  # noqa: BLE001  (network blip, paused database...)
            log.exception("could not reach the database; retrying in 10s")
            time.sleep(10)
            continue

        network_backoff = TRANSIENT_BACKOFF_INITIAL_SECONDS

        if job is None:
            time.sleep(settings.worker_poll_seconds)
            continue

        try:
            processing_service.run_job(job)
        except _TRANSIENT_NETWORK_ERRORS as exc:
            log.warning(
                "Transient network error running job %s: %s; retrying in %.1fs",
                job.get("id"),
                exc,
                network_backoff,
            )
            time.sleep(network_backoff)
            network_backoff = min(network_backoff * 2, TRANSIENT_BACKOFF_MAX_SECONDS)

    log.info("worker stopped")


if __name__ == "__main__":
    main()
