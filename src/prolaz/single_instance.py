"""Zaštita od dviju aktivnih instanci aplikacije (APP-006)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QLockFile, QObject, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket


class SingleInstanceGuard(QObject):
    """Osigurava jednu aktivnu GUI instancu koristeći QLockFile i QLocalServer.

    Druga instanca detektira postojeću, šalje zahtjev za aktivaciju prozora
    i odmah završava bez otvaranja baze podataka ili kamere.
    """

    activation_requested = Signal()

    def __init__(
        self,
        *,
        lock_path: Path,
        server_name: str,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._lock_path = lock_path
        self._server_name = server_name
        self._lock: QLockFile | None = None
        self._server: QLocalServer | None = None
        self._is_primary = False

    @property
    def is_primary(self) -> bool:
        return self._is_primary

    def acquire_or_notify(self, *, timeout_ms: int = 300) -> bool:
        """Pokušava preuzeti lock. Ako već postoji živa instanca, šalje joj signal za fokus."""
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock = QLockFile(str(self._lock_path))
        lock.setStaleLockTime(0)
        if not lock.tryLock(50):
            # Pokušaj javiti postojećoj instanci da podigne prozor
            sock = QLocalSocket(self)
            sock.connectToServer(self._server_name)
            if sock.waitForConnected(timeout_ms):
                sock.write(b"ACTIVATE\n")
                sock.flush()
                sock.waitForBytesWritten(timeout_ms)
                sock.disconnectFromServer()
            self._is_primary = False
            return False

        self._lock = lock
        # Očisti eventualni stari socket file nakon pada prethodnog procesa
        QLocalServer.removeServer(self._server_name)
        server = QLocalServer(self)
        server.newConnection.connect(self._on_new_connection)
        if server.listen(self._server_name):
            self._server = server
        self._is_primary = True
        return True

    def _on_new_connection(self) -> None:
        if self._server is None:
            return
        while self._server.hasPendingConnections():
            conn = self._server.nextPendingConnection()
            if conn is None:
                continue
            conn.waitForReadyRead(100)
            _ = bytes(conn.readAll())
            conn.disconnectFromServer()
            conn.deleteLater()
            self.activation_requested.emit()

    def release(self) -> None:
        if self._server is not None:
            self._server.close()
            self._server = None
            QLocalServer.removeServer(self._server_name)
        if self._lock is not None:
            self._lock.unlock()
            self._lock = None
        self._is_primary = False
