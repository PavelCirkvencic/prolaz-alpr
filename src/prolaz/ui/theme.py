"""Centralni vizualni sustav aplikacije Prolaz · ALPR laboratorij (SDD §16.4, UIBASE-001, UIBASE-007)."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtGui import QFont, QFontDatabase

# Paleta iz SDD §16.4 (visoki kontrast >= 4.5:1 na svijetloj laboratorijskoj podlozi)
COLOR_BG = "#F4F6F8"
COLOR_SURFACE = "#FFFFFF"
COLOR_VIDEO_BG = "#11161C"
COLOR_TEXT_PRIMARY = "#17212B"
COLOR_TEXT_SECONDARY = "#52606D"
COLOR_BORDER = "#D6DEE5"
COLOR_PRIMARY = "#175CD3"
COLOR_PRIMARY_HOVER = "#144DB3"
COLOR_PRIMARY_TEXT = "#FFFFFF"

COLOR_ALLOWED = "#146C43"
COLOR_ALLOWED_BG = "#E8F5EE"
COLOR_DENIED = "#B42318"
COLOR_DENIED_BG = "#FEECEB"
COLOR_WARNING = "#8A4B08"
COLOR_WARNING_BG = "#FEF5E7"
COLOR_NEUTRAL = "#3E4C59"
COLOR_NEUTRAL_BG = "#EDF2F7"

# Razmaci po skali 4/8/12/16/24/32 px
SPACE_XS = 4
SPACE_SM = 8
SPACE_MD = 12
SPACE_LG = 16
SPACE_XL = 24
SPACE_2XL = 32


@dataclass
class MotionSettings:
    """Centralna postavka smanjene animacije (UIBASE-007, SDD §16.9)."""

    reduced_motion: bool = False


MOTION_SETTINGS = MotionSettings(reduced_motion=False)


def system_ui_font(point_size: int = 13, *, bold: bool = False) -> QFont:
    font = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)
    font.setPointSize(point_size)
    font.setBold(bold)
    return font


def system_mono_font(point_size: int = 34, *, bold: bool = True) -> QFont:
    font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    font.setPointSize(point_size)
    font.setBold(bold)
    return font


def _relative_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    """WCAG 2.1 omjer kontrasta između boje teksta i pozadine."""
    l1 = _relative_luminance(fg_hex)
    l2 = _relative_luminance(bg_hex)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def build_app_stylesheet() -> str:
    """Centralni Qt StyleSheet temeljen na SDD §16.4 bez vanjskih resursa i mrežnih fontova."""
    return f"""
    QMainWindow, QWidget {{
        background-color: {COLOR_BG};
        color: {COLOR_TEXT_PRIMARY};
        font-size: 14px;
    }}
    QFrame#Card, QGroupBox {{
        background-color: {COLOR_SURFACE};
        border: 1px solid {COLOR_BORDER};
        border-radius: 10px;
    }}
    QGroupBox {{
        margin-top: 10px;
        padding-top: 12px;
        font-weight: 600;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 12px;
        padding: 0 4px;
        color: {COLOR_TEXT_PRIMARY};
    }}
    QFrame#TopBar {{
        background-color: {COLOR_SURFACE};
        border-bottom: 1px solid {COLOR_BORDER};
    }}
    QFrame#NavRail {{
        background-color: {COLOR_SURFACE};
        border-right: 1px solid {COLOR_BORDER};
    }}
    QPushButton {{
        background-color: {COLOR_SURFACE};
        color: {COLOR_TEXT_PRIMARY};
        border: 1px solid {COLOR_BORDER};
        border-radius: 8px;
        padding: 8px 14px;
        min-height: 22px;
        font-weight: 500;
    }}
    QPushButton:hover {{
        background-color: #EEF2F6;
        border-color: #B8C4CF;
    }}
    QPushButton:focus {{
        border: 2px solid {COLOR_PRIMARY};
    }}
    QPushButton:disabled {{
        background-color: #F0F2F5;
        color: #7B8794;
        border-color: #E1E7EC;
    }}
    QPushButton#PrimaryButton {{
        background-color: {COLOR_PRIMARY};
        color: {COLOR_PRIMARY_TEXT};
        border: 1px solid {COLOR_PRIMARY};
        font-weight: 600;
    }}
    QPushButton#PrimaryButton:hover {{
        background-color: {COLOR_PRIMARY_HOVER};
    }}
    QPushButton#PrimaryButton:disabled {{
        background-color: #9CB8E8;
        border-color: #9CB8E8;
        color: #FFFFFF;
    }}
    QPushButton#DangerButton {{
        background-color: {COLOR_DENIED_BG};
        color: {COLOR_DENIED};
        border: 1px solid #F4B4AF;
        font-weight: 600;
    }}
    QPushButton#DangerButton:hover {{
        background-color: #FADBD8;
    }}
    QPushButton#SuccessButton {{
        background-color: {COLOR_ALLOWED};
        color: #FFFFFF;
        border: 1px solid {COLOR_ALLOWED};
        font-weight: 600;
    }}
    QPushButton#SuccessButton:hover {{
        background-color: #0F5534;
    }}
    QPushButton#SuccessButton:disabled {{
        background-color: #CBD5E1;
        border-color: #CBD5E1;
        color: #64748B;
    }}
    QPushButton#NavButton {{
        text-align: left;
        padding: 10px 14px;
        border: 1px solid transparent;
        border-radius: 8px;
        background-color: transparent;
        color: {COLOR_TEXT_PRIMARY};
        font-size: 14px;
        font-weight: 500;
    }}
    QPushButton#NavButton:hover {{
        background-color: #EEF2F6;
    }}
    QPushButton#NavButton[active="true"], QPushButton#NavButton:checked {{
        background-color: #E7F0FD;
        color: {COLOR_PRIMARY};
        border: 1px solid #BDD4F9;
        font-weight: 700;
    }}
    QPushButton#DirectionToggle {{
        padding: 8px 16px;
        font-weight: 600;
    }}
    QPushButton#DirectionToggle:checked {{
        background-color: {COLOR_PRIMARY};
        color: #FFFFFF;
        border-color: {COLOR_PRIMARY};
    }}
    QLineEdit, QComboBox, QSpinBox, QDateTimeEdit, QPlainTextEdit {{
        background-color: {COLOR_SURFACE};
        color: {COLOR_TEXT_PRIMARY};
        border: 1px solid {COLOR_BORDER};
        border-radius: 6px;
        padding: 6px 10px;
        min-height: 22px;
    }}
    QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus {{
        border: 2px solid {COLOR_PRIMARY};
    }}
    QTableView {{
        background-color: {COLOR_SURFACE};
        alternate-background-color: #F8FAFC;
        gridline-color: {COLOR_BORDER};
        border: 1px solid {COLOR_BORDER};
        border-radius: 8px;
        selection-background-color: #DCE9FC;
        selection-color: {COLOR_TEXT_PRIMARY};
    }}
    QHeaderView::section {{
        background-color: #F0F4F8;
        color: {COLOR_TEXT_PRIMARY};
        padding: 8px;
        border: none;
        border-bottom: 1px solid {COLOR_BORDER};
        font-weight: 600;
    }}
    QLabel#SectionTitle {{
        font-size: 22px;
        font-weight: 700;
        color: {COLOR_TEXT_PRIMARY};
        background-color: transparent;
    }}
    QLabel#MutedLabel {{
        color: {COLOR_TEXT_SECONDARY};
        font-size: 13px;
        background-color: transparent;
    }}
    QLabel#SimBadge {{
        background-color: {COLOR_WARNING_BG};
        color: {COLOR_WARNING};
        border: 1px solid #F2C98A;
        border-radius: 6px;
        padding: 4px 10px;
        font-weight: 700;
        font-size: 12px;
    }}
    QStatusBar {{
        background-color: {COLOR_SURFACE};
        border-top: 1px solid {COLOR_BORDER};
        color: {COLOR_TEXT_SECONDARY};
        font-size: 13px;
    }}
    """
