"""Baza Qt QAbstractTableModel za velike tablice bez stvaranja widgeta po ćeliji (UIBASE-005)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt


@dataclass(frozen=True)
class ColumnSpec:
    header: str
    display_fn: Callable[[Any], str]
    sort_fn: Callable[[Any], Any] | None = None
    alignment: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter


class RecordTableModel(QAbstractTableModel):
    """Generički QAbstractTableModel koji podržava paginirane retke i razdvojene sort vrijednosti."""

    SORT_ROLE = Qt.ItemDataRole.UserRole + 1

    def __init__(self, columns: list[ColumnSpec], parent=None) -> None:
        super().__init__(parent)
        self._columns = list(columns)
        self._rows: list[Any] = []

    def set_rows(self, rows: list[Any]) -> None:
        self.beginResetModel()
        self._rows = list(rows)
        self.endResetModel()

    def set_headers(self, headers: list[str]) -> None:
        """Ažurira naslove stupaca i osvježava prikaz ćelija (npr. pri promjeni jezika)."""
        if len(headers) != len(self._columns):
            return
        self._columns = [
            ColumnSpec(h, col.display_fn, col.sort_fn, col.alignment)
            for h, col in zip(headers, self._columns, strict=True)
        ]
        if self._columns:
            self.headerDataChanged.emit(Qt.Orientation.Horizontal, 0, len(self._columns) - 1)
        if self._rows:
            top_left = self.index(0, 0)
            bottom_right = self.index(len(self._rows) - 1, len(self._columns) - 1)
            self.dataChanged.emit(top_left, bottom_right)

    def row_at(self, row_index: int) -> Any | None:
        if 0 <= row_index < len(self._rows):
            return self._rows[row_index]
        return None

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802, B008
        if parent.isValid():
            return 0
        return len(self._rows)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802, B008
        if parent.isValid():
            return 0
        return len(self._columns)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole) -> Any:  # noqa: N802
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            if 0 <= section < len(self._columns):
                return self._columns[section].header
        return None

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid():
            return None
        row = self._rows[index.row()]
        col = self._columns[index.column()]
        if role == Qt.ItemDataRole.DisplayRole:
            return col.display_fn(row)
        if role == self.SORT_ROLE:
            return col.sort_fn(row) if col.sort_fn is not None else col.display_fn(row)
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return int(col.alignment)
        return None

    def sort(self, column: int, order: Qt.SortOrder = Qt.SortOrder.AscendingOrder) -> None:
        if not (0 <= column < len(self._columns)):
            return
        col = self._columns[column]
        key_fn = col.sort_fn or col.display_fn
        reverse = order == Qt.SortOrder.DescendingOrder
        self.layoutAboutToBeChanged.emit()
        self._rows.sort(
            key=lambda r: (key_fn(r) is None, str(key_fn(r)) if isinstance(key_fn(r), str) else key_fn(r)),
            reverse=reverse,
        )
        self.layoutChanged.emit()
