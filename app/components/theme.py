"""VAE LAB — Futuristic deep-purple AI SaaS design system inspired by reference UI."""

from __future__ import annotations

import html
import re
from typing import Iterable, Mapping, Sequence
import streamlit as st

from vae_aug.logging_utils import get_logger

_LOGGER = get_logger("app.theme")
_SAFE_CSS_COLOR_RE = re.compile(
    r"^(?:#[0-9a-fA-F]{3}|#[0-9a-fA-F]{4}|#[0-9a-fA-F]{6}|#[0-9a-fA-F]{8}"
    r"|rgb\(\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}\s*\)"
    r"|rgba\(\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*(?:0|1|0?\.\d+)\s*\))$"
)
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")


def _sanitize_css_color(value: object, fallback: str) -> str:
    """Allows only safe hex or rgb()/rgba() CSS colors to prevent CSS injection."""
    if isinstance(value, str):
        candidate = value.strip()
        if _SAFE_CSS_COLOR_RE.fullmatch(candidate):
            return candidate
    _LOGGER.warning("Rejected unsafe CSS color value %r; using fallback %s", value, fallback)
    return fallback

# Design Tokens (deep plum/obsidian + vibrant violet-to-cyan gradients)
BG_BASE = "#0C071A"
BG_SIDEBAR = "#150B2E"
BG_SURFACE = "#180F32"
BG_ELEVATED = "#1F1440"
BORDER_SUBTLE = "rgba(167, 139, 250, 0.16)"
BORDER_ACCENT = "rgba(139, 92, 246, 0.45)"
TEXT_PRIMARY = "#F5F3FF"
TEXT_SECONDARY = "#A59BC4"
VIOLET = "#8B5CF6"
LAVENDER = "#A78BFA"
CYAN = "#38BDF8"
EMERALD = "#34D399"
AMBER = "#FBBF24"
ROSE = "#FB7185"

BADGE_TOKENS: dict[str, tuple[str, str, str, str]] = {
    "LEGACY_CONFOUNDED": ("LEGACY · CONFOUNDED", "rgba(251, 113, 133, 0.15)", "#FDA4AF", "rgba(251, 113, 133, 0.40)"),
    "CORRECTED_SINGLE_SEED": ("CORRECTED · SINGLE SEED", "rgba(139, 92, 246, 0.18)", "#C4B5FD", "rgba(167, 139, 250, 0.42)"),
    "SINGLE_SEED_PLATFORM": ("PLATFORM · SINGLE SEED", "rgba(56, 189, 248, 0.15)", "#7DD3FC", "rgba(56, 189, 248, 0.38)"),
    "MULTI_SEED_VERIFIED": ("MULTI-SEED VERIFIED", "rgba(52, 211, 153, 0.15)", "#6EE7B7", "rgba(52, 211, 153, 0.38)"),
    "SMOKE_TEST": ("SMOKE TEST", "rgba(251, 191, 36, 0.15)", "#FDE68A", "rgba(251, 191, 36, 0.38)"),
}

TONE_COLORS: dict[str, tuple[str, str, str]] = {
    "info": ("rgba(139, 92, 246, 0.12)", "#DDD6FE", "rgba(167, 139, 250, 0.34)"),
    "success": ("rgba(52, 211, 153, 0.11)", "#A7F3D0", "rgba(52, 211, 153, 0.34)"),
    "warning": ("rgba(251, 191, 36, 0.11)", "#FDE68A", "rgba(251, 191, 36, 0.36)"),
    "danger": ("rgba(251, 113, 133, 0.13)", "#FECDD3", "rgba(251, 113, 133, 0.42)"),
    "neutral": ("rgba(167, 139, 250, 0.08)", "#E9E5FF", "rgba(167, 139, 250, 0.22)"),
}

_GLOBAL_CSS = """
<style>
:root {
  --vl-bg: #0C071A;
  --vl-sidebar: #150B2E;
  --vl-surface: #180F32;
  --vl-elevated: #211545;
  --vl-border: rgba(167, 139, 250, 0.17);
  --vl-violet: #8B5CF6;
  --vl-cyan: #38BDF8;
  --vl-emerald: #34D399;
  --vl-text: #F5F3FF;
  --vl-muted: #A59BC4;
}

html, body, [class*="css"] {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
}

.stApp {
  background:
    radial-gradient(620px circle at 18% -4%, rgba(139, 92, 246, 0.22), transparent 58%),
    radial-gradient(520px circle at 92% 8%, rgba(56, 189, 248, 0.11), transparent 55%),
    radial-gradient(640px circle at 72% 96%, rgba(124, 58, 237, 0.12), transparent 58%),
    #0C071A;
  color: #F5F3FF;
}

.block-container {
  padding-top: 1.55rem;
  padding-bottom: 3rem;
  max-width: 1360px;
}

/* Sidebar: deep royal purple shell with sensible responsive width */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #1A0E3A 0%, #130929 55%, #0F0722 100%);
  border-right: 1px solid rgba(167, 139, 250, 0.16);
  box-shadow: 4px 0 28px rgba(0, 0, 0, 0.35);
}
section[data-testid="stSidebar"][aria-expanded="true"] {
  min-width: 260px !important;
  max-width: 295px !important;
}
@media (max-width: 1120px) {
  section[data-testid="stSidebar"][aria-expanded="true"] {
    min-width: 228px !important;
    max-width: 252px !important;
  }
}
section[data-testid="stSidebar"] .block-container {
  padding-top: 0.9rem;
}

/* Compact futuristic sidebar nav links */
section[data-testid="stSidebarNav"] {
  padding-top: 0.15rem;
  padding-bottom: 0.4rem;
}
section[data-testid="stSidebarNav"] ul {
  padding-top: 0.15rem;
}
section[data-testid="stSidebarNav"] a {
  border-radius: 999px;
  padding: 0.42rem 0.85rem;
  margin-bottom: 0.20rem;
  font-size: 0.85rem;
  font-weight: 500;
  color: #C4BBD9;
  border: 1px solid transparent;
  transition: all 0.18s ease;
}
section[data-testid="stSidebarNav"] a:hover {
  background: rgba(139, 92, 246, 0.16);
  border-color: rgba(167, 139, 250, 0.28);
  color: #FFFFFF;
}
section[data-testid="stSidebarNav"] a[aria-current="page"] {
  background: linear-gradient(90deg, #7C3AED 0%, #8B5CF6 48%, #38BDF8 100%);
  border-color: rgba(255, 255, 255, 0.18);
  color: #FFFFFF !important;
  font-weight: 600;
  box-shadow: 0 6px 20px rgba(139, 92, 246, 0.42);
}
section[data-testid="stSidebarNav"] a[aria-current="page"] span {
  color: #FFFFFF !important;
}

/* Brand block */
.vl-brand {
  display: flex;
  align-items: center;
  gap: 0.72rem;
  padding: 0.55rem 0.5rem 0.9rem 0.5rem;
  margin-bottom: 0.45rem;
  border-bottom: 1px solid rgba(167, 139, 250, 0.16);
}
.vl-logo {
  width: 38px;
  height: 38px;
  border-radius: 11px;
  background: linear-gradient(135deg, #EC4899 0%, #8B5CF6 52%, #38BDF8 100%);
  display: flex;
  align-items: center;
  justify-content: center;
  font-weight: 800;
  font-size: 0.92rem;
  color: #FFFFFF;
  letter-spacing: 0.03em;
  box-shadow: 0 0 22px rgba(139, 92, 246, 0.55);
  flex-shrink: 0;
}
.vl-brand-title {
  font-size: 1.02rem;
  font-weight: 800;
  color: #FFFFFF;
  letter-spacing: 0.04em;
  line-height: 1.08;
}
.vl-brand-sub {
  font-size: 0.64rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.11em;
  color: #A78BFA;
  margin-top: 0.22rem;
}

/* Sidebar context divider + footer card */
.vl-sb-label {
  font-family: 'Cascadia Mono', 'Consolas', 'Courier New', monospace;
  font-size: 0.65rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.12em;
  color: #8B7EB0;
  margin: 0.65rem 0 0.28rem 0;
  padding-top: 0.65rem;
  border-top: 1px solid rgba(167, 139, 250, 0.14);
}
.vl-sb-status {
  margin: 0.25rem 0 0.72rem 0;
  padding: 0.70rem 0.84rem;
  border-radius: 14px;
  background: linear-gradient(160deg, rgba(139, 92, 246, 0.20) 0%, rgba(56, 189, 248, 0.08) 100%);
  border: 1px solid rgba(167, 139, 250, 0.26);
}
.vl-sb-status-title {
  font-size: 0.75rem;
  font-weight: 700;
  color: #F5F3FF;
  display: flex;
  align-items: center;
  gap: 0.4rem;
}
.vl-sb-dot {
  width: 7px;
  height: 7px;
  border-radius: 999px;
  background: #34D399;
  box-shadow: 0 0 10px #34D399;
  display: inline-block;
}
.vl-sb-status-sub {
  font-size: 0.68rem;
  color: #B4AAD0;
  margin-top: 0.24rem;
  line-height: 1.38;
}

/* Hero & Page Headers */
.vl-page-header {
  position: relative;
  overflow: hidden;
  background: linear-gradient(135deg, rgba(31, 20, 64, 0.92) 0%, rgba(21, 12, 46, 0.95) 100%);
  border: 1px solid rgba(167, 139, 250, 0.22);
  border-radius: 18px;
  padding: 1.25rem 1.55rem;
  margin-bottom: 1.25rem;
  box-shadow: 0 12px 34px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.06);
}
.vl-page-header::before {
  content: "";
  position: absolute;
  top: 0; left: 0; right: 0; height: 2px;
  background: linear-gradient(90deg, #8B5CF6 0%, #38BDF8 65%, #34D399 100%);
}
.vl-hero {
  position: relative;
  overflow: hidden;
  background:
    radial-gradient(480px circle at 88% 20%, rgba(56, 189, 248, 0.16), transparent 55%),
    radial-gradient(440px circle at 10% 80%, rgba(139, 92, 246, 0.26), transparent 55%),
    linear-gradient(135deg, #211248 0%, #160C33 56%, #110828 100%);
  border: 1px solid rgba(167, 139, 250, 0.30);
  border-radius: 20px;
  padding: 1.7rem 1.95rem;
  margin-bottom: 1.25rem;
  box-shadow: 0 18px 46px rgba(0, 0, 0, 0.48), inset 0 1px 0 rgba(255, 255, 255, 0.08);
}
.vl-hero::before {
  content: "";
  position: absolute;
  top: 0; left: 0; right: 0; height: 2px;
  background: linear-gradient(90deg, #EC4899 0%, #8B5CF6 48%, #38BDF8 100%);
}
.vl-eyebrow {
  font-family: 'Cascadia Mono', 'Consolas', 'Courier New', monospace;
  font-size: 0.68rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.13em;
  background: linear-gradient(90deg, #C4B5FD, #38BDF8);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  margin-bottom: 0.38rem;
}
.vl-h1 {
  font-size: 1.65rem;
  font-weight: 700;
  color: #FFFFFF;
  letter-spacing: -0.025em;
  margin: 0;
  line-height: 1.18;
}
.vl-hero .vl-h1 {
  font-size: 2.15rem;
  font-weight: 800;
}
.vl-subtitle {
  font-size: 0.92rem;
  color: #B4AAD0;
  margin-top: 0.42rem;
  margin-bottom: 0;
  line-height: 1.5;
  max-width: 780px;
  text-wrap: balance;
}
.vl-header-row {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 1rem;
  flex-wrap: wrap;
}

/* Section header */
.vl-section {
  margin-top: 1.25rem;
  margin-bottom: 0.72rem;
  padding-bottom: 0.38rem;
  border-bottom: 1px solid rgba(167, 139, 250, 0.14);
}
.vl-section-title {
  font-size: 1.02rem;
  font-weight: 700;
  color: #F5F3FF;
  letter-spacing: -0.015em;
  margin: 0;
}
.vl-section-sub {
  font-size: 0.79rem;
  color: #A59BC4;
  margin-top: 0.16rem;
}

/* Premium KPI Cards: equal height, vertically separated label / value / badge */
.vl-kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 0.9rem;
  margin-bottom: 1.1rem;
  align-items: stretch;
}
.vl-kpi-grid--n3 {
  grid-template-columns: repeat(3, minmax(0, 1fr));
}
.vl-kpi-grid--n4 {
  grid-template-columns: repeat(4, minmax(0, 1fr));
}
/* Balanced 3 + 2 grid for 5 KPI cards (no orphan card on desktop or laptop) */
.vl-kpi-grid--n5 {
  grid-template-columns: repeat(6, minmax(0, 1fr));
}
.vl-kpi-grid--n5 > .vl-kpi:nth-child(-n+3) {
  grid-column: span 2;
}
.vl-kpi-grid--n5 > .vl-kpi:nth-child(n+4) {
  grid-column: span 3;
}
@media (max-width: 1279px) {
  .vl-kpi-grid--n4 {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .vl-kpi-grid--n3 {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .vl-kpi-grid--n3 > .vl-kpi:nth-child(3) {
    grid-column: span 2;
  }
}
@media (max-width: 1024px) {
  .vl-kpi-grid--n5 {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .vl-kpi-grid--n5 > .vl-kpi:nth-child(-n+3),
  .vl-kpi-grid--n5 > .vl-kpi:nth-child(n+4) {
    grid-column: span 1;
  }
  .vl-kpi-grid--n5 > .vl-kpi:nth-child(5) {
    grid-column: span 2;
  }
}
@media (max-width: 680px) {
  .vl-kpi-grid,
  .vl-kpi-grid--n3,
  .vl-kpi-grid--n4,
  .vl-kpi-grid--n5 {
    grid-template-columns: 1fr;
  }
  .vl-kpi-grid--n3 > .vl-kpi,
  .vl-kpi-grid--n5 > .vl-kpi {
    grid-column: span 1 !important;
  }
}
.vl-kpi {
  position: relative;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  min-width: 0;
  height: 100%;
  box-sizing: border-box;
  overflow-wrap: break-word;
  background: linear-gradient(160deg, #1E1340 0%, #140B2B 100%);
  border: 1px solid rgba(167, 139, 250, 0.20);
  border-radius: 16px;
  padding: 1.0rem 1.12rem;
  box-shadow: 0 10px 26px rgba(0, 0, 0, 0.32), inset 0 1px 0 rgba(255, 255, 255, 0.05);
  transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}
.vl-kpi:hover {
  transform: translateY(-2px);
  border-color: rgba(167, 139, 250, 0.48);
  box-shadow: 0 14px 32px rgba(91, 33, 182, 0.28);
}
.vl-kpi-body {
  display: flex;
  flex-direction: column;
  gap: 0.42rem;
  min-width: 0;
}
.vl-kpi-label {
  font-size: 0.69rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #A59BC4;
  line-height: 1.32;
  min-width: 0;
  overflow-wrap: break-word;
}
.vl-sym {
  text-transform: none !important;
  letter-spacing: 0;
  font-weight: 700;
}
.vl-kpi-value {
  font-size: 1.66rem;
  font-weight: 800;
  color: #FFFFFF;
  letter-spacing: -0.025em;
  line-height: 1.15;
  min-width: 0;
  overflow-wrap: break-word;
}
.vl-kpi-badge-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.35rem;
  min-width: 0;
  margin-top: 0.08rem;
}
.vl-kpi-sub {
  font-size: 0.74rem;
  color: #9388B5;
  margin-top: 0.36rem;
  line-height: 1.35;
  min-width: 0;
  overflow-wrap: break-word;
}
.vl-kpi-delta {
  font-family: 'Cascadia Mono', 'Consolas', 'Courier New', monospace;
  font-size: 0.65rem;
  font-weight: 600;
  padding: 0.16rem 0.52rem;
  border-radius: 999px;
  background: rgba(139, 92, 246, 0.18);
  color: #DDD6FE;
  border: 1px solid rgba(167, 139, 250, 0.30);
  white-space: normal;
  word-break: break-word;
  overflow-wrap: anywhere;
  max-width: 100%;
  line-height: 1.28;
  display: inline-flex;
  align-items: center;
}
.vl-kpi-delta.good { background: rgba(52, 211, 153, 0.16); color: #6EE7B7; border-color: rgba(52, 211, 153, 0.34); }
.vl-kpi-delta.cyan { background: rgba(56, 189, 248, 0.15); color: #7DD3FC; border-color: rgba(56, 189, 248, 0.34); }
.vl-kpi-delta.warn { background: rgba(251, 191, 36, 0.15); color: #FDE68A; border-color: rgba(251, 191, 36, 0.34); }
.vl-kpi-delta.bad  { background: rgba(251, 113, 133, 0.15); color: #FDA4AF; border-color: rgba(251, 113, 133, 0.36); }

.vl-spark {
  display: flex;
  align-items: flex-end;
  gap: 5px;
  height: 30px;
  margin-top: 0.75rem;
}
.vl-spark-bar {
  flex: 1;
  border-radius: 4px 4px 2px 2px;
  min-height: 5px;
  opacity: 0.92;
}
.vl-spark-bar.violet { background: linear-gradient(180deg, #A78BFA 0%, rgba(76, 29, 149, 0.35) 100%); }
.vl-spark-bar.cyan   { background: linear-gradient(180deg, #38BDF8 0%, rgba(14, 116, 144, 0.32) 100%); }
.vl-spark-bar.good   { background: linear-gradient(180deg, #34D399 0%, rgba(6, 95, 70, 0.32) 100%); }
.vl-spark-bar.warn   { background: linear-gradient(180deg, #FBBF24 0%, rgba(146, 64, 14, 0.30) 100%); }

/* Neural Activity-style run feed */
.vl-feed-item {
  display: flex;
  align-items: flex-start;
  gap: 0.75rem;
  padding: 0.68rem 0.25rem;
  border-bottom: 1px solid rgba(167, 139, 250, 0.11);
}
.vl-feed-item:last-child { border-bottom: none; }
.vl-feed-icon {
  width: 28px;
  height: 28px;
  border-radius: 8px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 0.78rem;
  flex-shrink: 0;
  margin-top: 2px;
}
.vl-feed-title {
  font-size: 0.84rem;
  font-weight: 600;
  color: #F5F3FF;
  line-height: 1.25;
}
.vl-feed-sub {
  font-size: 0.74rem;
  color: #A59BC4;
  margin-top: 0.14rem;
  line-height: 1.38;
}

/* Badges & Pills */
.vl-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.24rem 0.68rem;
  border-radius: 999px;
  font-family: 'Cascadia Mono', 'Consolas', 'Courier New', monospace;
  font-size: 0.66rem;
  font-weight: 600;
  letter-spacing: 0.05em;
  white-space: nowrap;
}
.vl-mono-pill {
  display: inline-block;
  font-family: 'Cascadia Mono', 'Consolas', 'Courier New', monospace;
  font-size: 0.72rem;
  padding: 0.18rem 0.56rem;
  border-radius: 999px;
  background: rgba(139, 92, 246, 0.14);
  border: 1px solid rgba(167, 139, 250, 0.30);
  color: #DDD6FE;
  white-space: nowrap;
  flex-shrink: 0;
}

/* Callout banners */
.vl-callout {
  border-radius: 13px;
  padding: 0.8rem 1.05rem;
  margin: 0.65rem 0 1rem 0;
  font-size: 0.85rem;
  line-height: 1.5;
  backdrop-filter: blur(6px);
}
.vl-inline-code {
  font-family: 'Cascadia Mono', 'Consolas', 'Courier New', monospace;
  font-size: 0.82em;
  padding: 0.10rem 0.34rem;
  border-radius: 5px;
  background: rgba(12, 7, 26, 0.55);
  border: 1px solid rgba(167, 139, 250, 0.28);
  color: inherit;
}

/* Pipeline flow nodes */
.vl-flow {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
  margin: 0.5rem 0 0.9rem 0;
}
.vl-flow-node {
  background: linear-gradient(160deg, #211546 0%, #160D31 100%);
  border: 1px solid rgba(167, 139, 250, 0.32);
  border-radius: 999px;
  padding: 0.42rem 0.86rem;
  font-family: 'Cascadia Mono', 'Consolas', 'Courier New', monospace;
  font-size: 0.72rem;
  color: #EDE9FE;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
}
.vl-flow-arrow {
  background: linear-gradient(90deg, #A78BFA, #38BDF8);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  font-weight: 800;
  font-size: 0.92rem;
}

/* Action orb (subtle reference accent on Home) */
.vl-orb-wrap {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 0.35rem;
  padding: 0.75rem 0 0.4rem 0;
  pointer-events: none;
  user-select: none;
}
.vl-orb {
  width: 44px;
  height: 44px;
  border-radius: 999px;
  background: linear-gradient(135deg, rgba(139, 92, 246, 0.35) 0%, rgba(56, 189, 248, 0.25) 100%);
  border: 1px solid rgba(167, 139, 250, 0.30);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.05rem;
  color: #DDD6FE;
  opacity: 0.85;
}
.vl-orb-caption {
  font-family: 'Cascadia Mono', 'Consolas', 'Courier New', monospace;
  font-size: 0.62rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #8B7EB0;
}

/* Native Streamlit container & widget polish */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: linear-gradient(170deg, rgba(28, 17, 58, 0.86) 0%, rgba(19, 11, 41, 0.90) 100%);
  border: 1px solid rgba(167, 139, 250, 0.18) !important;
  border-radius: 16px !important;
  padding: 0.32rem;
  box-shadow: 0 10px 28px rgba(0, 0, 0, 0.30);
  transition: border-color 0.18s ease;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
  border-color: rgba(167, 139, 250, 0.34) !important;
}

button[data-baseweb="tab"] {
  font-size: 0.86rem;
  font-weight: 600;
  color: #A59BC4;
  padding: 0.58rem 1rem;
  transition: color 0.15s ease;
}
button[data-baseweb="tab"][aria-selected="true"] {
  color: #FFFFFF;
}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
  background: linear-gradient(90deg, #8B5CF6 0%, #38BDF8 100%);
  height: 3px;
  border-radius: 999px;
}

div[data-testid="stExpander"] details {
  background: #170E31;
  border: 1px solid rgba(167, 139, 250, 0.18);
  border-radius: 14px;
}
div[data-testid="stDataFrame"] {
  border: 1px solid rgba(167, 139, 250, 0.18);
  border-radius: 14px;
  overflow: hidden;
}

/* Vibrant violet-to-cyan primary button */
div.stButton > button[kind="primary"] {
  background: linear-gradient(90deg, #7C3AED 0%, #8B5CF6 50%, #38BDF8 100%);
  border: none;
  border-radius: 999px;
  color: #FFFFFF;
  font-weight: 700;
  padding: 0.48rem 1.25rem;
  box-shadow: 0 6px 20px rgba(139, 92, 246, 0.42);
  transition: transform 0.15s ease, filter 0.15s ease;
}
div.stButton > button[kind="primary"]:not(:disabled):hover {
  filter: brightness(1.09);
  transform: translateY(-1px);
}
div.stButton > button[kind="primary"]:disabled,
div.stButton > button[kind="primary"][aria-disabled="true"],
div.stButton > button[kind="primaryFormSubmit"]:disabled,
div.stButton > button[kind="primaryFormSubmit"][aria-disabled="true"],
div.stFormSubmitButton > button[kind="primary"]:disabled,
div.stFormSubmitButton > button[kind="primary"][aria-disabled="true"],
div.stFormSubmitButton > button[kind="primaryFormSubmit"]:disabled,
div.stFormSubmitButton > button[kind="primaryFormSubmit"][aria-disabled="true"] {
  background: rgba(58, 45, 94, 0.45) !important;
  border: 1px solid rgba(167, 139, 250, 0.22) !important;
  color: rgba(196, 187, 217, 0.58) !important;
  box-shadow: none !important;
  opacity: 0.65 !important;
  cursor: not-allowed !important;
  filter: none !important;
  transform: none !important;
}
div.stButton > button:not([kind="primary"]),
div.stDownloadButton > button {
  background: rgba(33, 21, 69, 0.85);
  border: 1px solid rgba(167, 139, 250, 0.28);
  border-radius: 999px;
  color: #EDE9FE;
  font-weight: 600;
  transition: border-color 0.15s ease, background 0.15s ease;
}
div.stButton > button:not([kind="primary"]):hover,
div.stDownloadButton > button:hover {
  border-color: #38BDF8;
  background: rgba(139, 92, 246, 0.22);
  color: #FFFFFF;
}

div[data-testid="stImage"] img {
  border-radius: 12px;
  border: 1px solid rgba(167, 139, 250, 0.22);
  box-shadow: 0 8px 22px rgba(0, 0, 0, 0.35);
}

div[data-testid="stMetric"] {
  background: linear-gradient(160deg, #1E1340 0%, #140B2B 100%);
  border: 1px solid rgba(167, 139, 250, 0.20);
  border-radius: 14px;
  padding: 0.82rem 1rem;
  height: 100%;
  box-sizing: border-box;
  display: flex;
  flex-direction: column;
  justify-content: center;
}
div[data-testid="stMetricLabel"] {
  color: #A59BC4;
  font-size: 0.76rem;
}
@media (max-width: 1400px) {
  div[data-testid="stMetricValue"] {
    font-size: 1.55rem !important;
    line-height: 1.2 !important;
  }
}

/* Home All Workspaces: equal card heights & 2x2 grid below 1360px */
div[data-testid="stHorizontalBlock"]:has(.vl-ws-card) {
  align-items: stretch !important;
}
div[data-testid="stHorizontalBlock"]:has(.vl-ws-card) > div[data-testid="stColumn"] {
  display: flex;
  flex-direction: column;
}
div[data-testid="stHorizontalBlock"]:has(.vl-ws-card) div[data-testid="stVerticalBlockBorderWrapper"] {
  height: 100% !important;
  display: flex;
  flex-direction: column;
}
@media (max-width: 1359px) {
  div[data-testid="stHorizontalBlock"]:has(.vl-ws-card) {
    display: grid !important;
    grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    gap: 0.9rem !important;
  }
  div[data-testid="stHorizontalBlock"]:has(.vl-ws-card) > div[data-testid="stColumn"] {
    width: 100% !important;
    min-width: 0 !important;
    flex: none !important;
  }
}

/* Page link styling inside Home workspace cards */
div[data-testid="stPageLink-NavLink"] a {
  color: #7DD3FC !important;
  font-weight: 600;
  font-size: 0.82rem;
}
div[data-testid="stPageLink-NavLink"] a,
div[data-testid="stPageLink-NavLink"] a p,
div[data-testid="stPageLink-NavLink"] a span {
  white-space: normal !important;
  overflow: visible !important;
  text-overflow: clip !important;
}
div[data-testid="stPageLink-NavLink"] a:hover {
  color: #FFFFFF !important;
}

/* Keyboard focus visibility */
section[data-testid="stSidebarNav"] a:focus-visible,
div.stButton > button:focus-visible,
div.stDownloadButton > button:focus-visible,
div[data-testid="stPageLink-NavLink"] a:focus-visible,
button[data-baseweb="tab"]:focus-visible,
div[data-testid="stExpander"] summary:focus-visible,
a:focus-visible,
button:focus-visible {
  outline: 2px solid #38BDF8 !important;
  outline-offset: 2px !important;
  box-shadow: 0 0 0 4px rgba(56, 189, 248, 0.25) !important;
}

/* Respect OS reduced-motion preferences */
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
    scroll-behavior: auto !important;
  }
  .vl-kpi:hover,
  div.stButton > button[kind="primary"]:hover {
    transform: none !important;
  }
}
</style>
"""


def inject_global_css() -> None:
    """Injects the unified VAE LAB futuristic dark-purple stylesheet."""
    st.markdown(_GLOBAL_CSS, unsafe_allow_html=True)


def render_brand_sidebar() -> None:
    """Renders the cohesive VAE LAB brand header and subtle environment status pill."""
    with st.sidebar:
        st.markdown(
            """
            <div class="vl-brand">
              <div class="vl-logo">VL</div>
              <div>
                <div class="vl-brand-title">VAE LAB</div>
                <div class="vl-brand-sub">Synthetic Intelligence</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def build_sidebar_status_html(
    *,
    environment: str = "production",
    training_enabled: bool = False,
    hashes_verified: bool | None = None,
) -> str:
    """Builds accurate sidebar runtime status HTML without claiming unverified checks."""
    env_label = html.escape((str(environment).strip() or "unknown").upper())
    if training_enabled:
        dot_color = "#FBBF24"
        title = "Training Enabled"
        mode_text = "Isolated runs/ allowed"
    else:
        dot_color = "#34D399"
        title = "Read-Only Mode"
        mode_text = "Training disabled"

    if hashes_verified is True:
        hash_text = "SHA-256 verified"
    elif hashes_verified is False:
        hash_text = "SHA-256 mismatch"
    else:
        hash_text = "SHA-256 not verified"

    return (
        '<div class="vl-sb-status">'
        f'<div class="vl-sb-status-title"><span class="vl-sb-dot" '
        f'style="background:{dot_color};box-shadow:0 0 10px {dot_color};"></span>'
        f'{html.escape(title)}</div>'
        f'<div class="vl-sb-status-sub">Env: {env_label} · {html.escape(mode_text)}<br/>'
        f'Historical outputs/ protected · {html.escape(hash_text)}</div>'
        '</div>'
    )


def render_sidebar_status_card(
    *,
    environment: str = "production",
    training_enabled: bool = False,
    hashes_verified: bool | None = None,
) -> None:
    """Compact runtime status card placed directly below the brand header so it stays visible."""
    with st.sidebar:
        st.markdown(
            build_sidebar_status_html(
                environment=environment,
                training_enabled=training_enabled,
                hashes_verified=hashes_verified,
            ),
            unsafe_allow_html=True,
        )


def format_badge_html(badge_key: str) -> str:
    label, bg, fg, border = BADGE_TOKENS.get(
        badge_key,
        (badge_key or "UNSPECIFIED", "rgba(167,139,250,0.12)", "#DDD6FE", "rgba(167,139,250,0.28)"),
    )
    return (
        f'<span class="vl-badge" style="background:{bg};color:{fg};'
        f'border:1px solid {border};">● {html.escape(label)}</span>'
    )


def render_badge(badge_key: str) -> None:
    st.markdown(format_badge_html(badge_key), unsafe_allow_html=True)


def render_page_header(
    title: str,
    subtitle: str,
    eyebrow: str = "VAE LAB WORKSPACE",
    badge_key: str | None = None,
    hero: bool = False,
) -> None:
    cls = "vl-hero" if hero else "vl-page-header"
    badge_html = format_badge_html(badge_key) if badge_key else ""
    st.markdown(
        f"""
        <div class="{cls}">
          <div class="vl-header-row">
            <div>
              <div class="vl-eyebrow">{html.escape(eyebrow)}</div>
              <h1 class="vl-h1">{html.escape(title)}</h1>
              <p class="vl-subtitle">{html.escape(subtitle)}</p>
            </div>
            <div>{badge_html}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: str | None = None) -> None:
    sub_html = f'<div class="vl-section-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="vl-section"><div class="vl-section-title">{html.escape(title)}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def _spark_html(bars: Sequence[float] | None, tone: str) -> str:
    if not bars:
        return ""
    vals = [float(v) for v in bars]
    lo, hi = min(vals), max(vals)
    span = (hi - lo) if hi > lo else 1.0
    bar_cls = tone if tone in ("cyan", "good", "warn") else "violet"
    spans = []
    for v in vals:
        pct = 24.0 + 76.0 * ((v - lo) / span) if hi > lo else 60.0
        spans.append(f'<div class="vl-spark-bar {bar_cls}" style="height:{pct:.0f}%;"></div>')
    return f'<div class="vl-spark">{"".join(spans)}</div>'


def _escape_preserving_math_symbols(text: str) -> str:
    """Escapes HTML while wrapping lowercase Greek symbols so uppercase CSS preserves case."""
    escaped = html.escape(text)
    for sym in ("σ", "β", "α", "τ", "μ", "λ"):
        if sym in escaped:
            escaped = escaped.replace(sym, f'<span class="vl-sym">{sym}</span>')
    return escaped


def render_kpi_row(items: Iterable[Mapping[str, object]]) -> None:
    """Renders equal-height KPI cards with vertically separated label, value, and badge."""
    item_list = list(items)
    cards = []
    for item in item_list:
        label = _escape_preserving_math_symbols(str(item.get("label", "")))
        value = html.escape(str(item.get("value", "—")))
        delta = item.get("delta")
        sub = item.get("sub")
        tone = str(item.get("tone", "violet"))
        delta_cls = f"vl-kpi-delta {tone}" if tone in ("good", "cyan", "warn", "bad") else "vl-kpi-delta"
        badge_row = (
            f'<div class="vl-kpi-badge-row"><span class="{delta_cls}">{html.escape(str(delta))}</span></div>'
            if delta
            else ""
        )
        sub_html = f'<div class="vl-kpi-sub">{html.escape(str(sub))}</div>' if sub else ""
        spark_html = _spark_html(item.get("spark"), tone)  # type: ignore[arg-type]
        footer_html = f'<div class="vl-kpi-footer">{sub_html}{spark_html}</div>' if (sub_html or spark_html) else ""
        cards.append(
            f'<div class="vl-kpi">'
            f'<div class="vl-kpi-body">'
            f'<div class="vl-kpi-label">{label}</div>'
            f'<div class="vl-kpi-value">{value}</div>'
            f'{badge_row}'
            f'</div>'
            f'{footer_html}'
            f'</div>'
        )
    count = len(cards)
    grid_cls = f"vl-kpi-grid vl-kpi-grid--n{count}" if count in (3, 4, 5) else "vl-kpi-grid"
    st.markdown(f'<div class="{grid_cls}">{"".join(cards)}</div>', unsafe_allow_html=True)


def _format_inline_code_safe(text: str) -> str:
    """Escapes HTML first, then converts safe Markdown `inline code` spans to <code> tags."""
    if not text:
        return ""
    escaped = html.escape(str(text), quote=True)
    return _INLINE_CODE_RE.sub(
        lambda m: f'<code class="vl-inline-code">{m.group(1)}</code>',
        escaped,
    )


def render_callout_html(message: str, tone: str = "info", title: str | None = None) -> str:
    """Builds safe, styled callout HTML with escaped content and inline-code support."""
    bg, fg, border = TONE_COLORS.get(tone, TONE_COLORS["info"])
    title_html = f"<strong>{html.escape(title, quote=True)}:</strong> " if title else ""
    body_html = _format_inline_code_safe(message)
    return (
        f'<div class="vl-callout" style="background:{bg};color:{fg};border:1px solid {border};">'
        f'{title_html}{body_html}</div>'
    )


def render_callout(message: str, tone: str = "info", title: str | None = None) -> None:
    st.markdown(render_callout_html(message, tone=tone, title=title), unsafe_allow_html=True)


def render_flow_diagram(steps: Iterable[str]) -> None:
    parts = []
    step_list = list(steps)
    for i, step in enumerate(step_list):
        parts.append(f'<span class="vl-flow-node">{html.escape(step)}</span>')
        if i < len(step_list) - 1:
            parts.append('<span class="vl-flow-arrow">→</span>')
    st.markdown(f'<div class="vl-flow">{"".join(parts)}</div>', unsafe_allow_html=True)


def render_activity_feed(items: Iterable[Mapping[str, str]]) -> None:
    """Renders a sleek Neural Activity-style feed strictly from real registered runs."""
    rows = []
    for item in items:
        icon = html.escape(item.get("icon", "◈"))
        bg = _sanitize_css_color(item.get("bg"), "rgba(139, 92, 246, 0.22)")
        fg = _sanitize_css_color(item.get("fg"), "#C4B5FD")
        title = html.escape(item.get("title", ""))
        sub = html.escape(item.get("sub", ""))
        tag = html.escape(item.get("tag", ""))
        rows.append(
            f'<div class="vl-feed-item">'
            f'<div class="vl-feed-icon" style="background:{bg};color:{fg};">{icon}</div>'
            f'<div style="flex:1;min-width:0;">'
            f'<div style="display:flex;justify-content:space-between;gap:0.5rem;">'
            f'<span class="vl-feed-title">{title}</span>'
            f'<span style="font-family:Cascadia Mono,Consolas,Courier New,monospace;font-size:0.66rem;color:#8B7EB0;">{tag}</span>'
            f'</div>'
            f'<div class="vl-feed-sub">{sub}</div>'
            f'</div></div>'
        )
    st.markdown("".join(rows), unsafe_allow_html=True)
