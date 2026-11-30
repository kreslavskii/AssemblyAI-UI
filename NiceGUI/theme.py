"""Shared component defaults and visual rules for the local interface."""

from nicegui import ui


def apply_defaults() -> None:
    """Configure Quasar components before adding their instances to the page."""
    ui.button.default_props("no-caps unelevated")
    for element in (ui.input, ui.select, ui.number, ui.textarea):
        element.default_props("dense outlined hide-bottom-space")
    ui.select.default_props("options-dense")
    ui.checkbox.default_props("dense size=32px")
    ui.toggle.default_props(
        "dense no-caps unelevated color=aai-surface text-color=secondary "
        "toggle-color=aai-selected toggle-text-color=primary"
    )


STYLE = """
:root {
    --aai-page: #f4f6f8;
    --aai-surface: #ffffff;
    --aai-sidebar: #fbfcfd;
    --aai-text: #263445;
    --aai-muted: #60758a;
    --aai-border: #d7e0e8;
    --aai-primary: #2b5e88;
    --aai-hover: #f0f4f7;
    --aai-selected: #dbe8f3;
    --aai-playing: #edf4fa;
    --aai-danger: #9b3636;
    --aai-radius-small: 4px;
    --aai-radius-control: 8px;
    --aai-radius-panel: 12px;
    --aai-space-1: 4px;
    --aai-space-2: 8px;
    --aai-space-3: 12px;
    --aai-space-subsection: 20px;
    --aai-space-section: 28px;
    --nicegui-default-gap: var(--aai-space-3);
}
body { background: var(--aai-page); color: var(--aai-text); font-size: 14px; }
.nicegui-content { padding: 12px 16px; }
.q-field { min-width: 0; }
.q-field__native, .q-field__input { font-size: 14px; line-height: 20px; }
.q-field--outlined .q-field__control { border-radius: var(--aai-radius-control); }
.q-field--outlined .q-field__control::before { border-color: var(--aai-border); }
.q-field--dense:not(.q-textarea) .q-field__control,
.q-field--dense:not(.q-textarea) .q-field__marginal { height: 44px; }
.q-field--dense:not(.q-textarea) .q-field__control { min-height: 44px; }
.q-field__label { font-size: 14px; }
.q-field--float .q-field__label { font-size: 16px; }
textarea { resize: none !important; }
.q-btn { font-size: 14px; line-height: 20px; min-height: 32px;
    border-radius: var(--aai-radius-control); text-transform: none;
    box-shadow: none; }
.q-btn::before { box-shadow: none; }
.q-btn .q-btn__content { line-height: 20px; }
.q-btn:not(.q-btn--round) { padding: 4px 12px; }
.q-btn.q-btn--dense:not(.q-btn--round) { min-height: 28px; padding: 4px 8px; }
.q-btn--outline::before { border-color: var(--aai-border); }
.q-btn .q-focus-helper { opacity: 0 !important; }
.q-btn--flat:hover, .q-btn--outline:hover { background: var(--aai-hover); }
.q-btn:focus-visible, .seg-btn:focus-visible, .hunk-btn:focus-visible,
.media-play:focus-visible, .media-seek:focus-visible {
    outline: 2px solid var(--aai-primary); outline-offset: 2px;
}
.q-btn-toggle { border: 1px solid var(--aai-border);
    border-radius: var(--aai-radius-control); padding: 4px;
    background: var(--aai-surface); gap: 4px; box-shadow: none; }
.q-btn-toggle > .q-btn { border-radius: var(--aai-radius-small) !important;
    min-height: 28px; padding: 4px 8px; box-shadow: none !important; }
.bg-aai-surface { background: var(--aai-surface); }
.bg-aai-selected { background: var(--aai-selected); }
.q-btn-toggle > .q-btn[aria-pressed="false"] {
    background: transparent !important; color: var(--aai-muted) !important;
}
.q-btn-toggle > .q-btn[aria-pressed="false"]:hover {
    background: var(--aai-hover) !important;
}
.q-btn-toggle > .q-btn[aria-pressed="true"] {
    background: var(--aai-selected) !important;
    color: var(--aai-primary) !important; font-weight: 600;
}
.q-checkbox__inner { font-size: 32px; }
.q-checkbox__label { font-size: 14px; line-height: 20px; }
.q-checkbox__bg { border-radius: var(--aai-radius-small); }
.q-header.app-header { background: var(--aai-surface); color: var(--aai-text);
    border-bottom: 1px solid var(--aai-border); min-height: 48px; }
.app-header .q-btn { color: var(--aai-primary) !important;
    background: transparent !important; }
.app-header .q-btn::before { border: 0; }
.app-header .q-btn:hover { background: var(--aai-hover) !important; }
.app-header .header-title { min-width: 0; flex: 1 1 auto; overflow: hidden; }
.app-header .header-title > * { max-width: 100%; }
.q-footer.app-footer { background: var(--aai-surface); color: var(--aai-muted);
    border-top: 1px solid var(--aai-border); font-size: 12px; min-height: 28px; }
.app-footer .q-btn { font-size: 12px; }
.footer-link { cursor: pointer; color: var(--aai-primary); white-space: nowrap; }
.footer-link:hover { text-decoration: underline; }
.ellipsis-1 { overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
    min-width: 0; }
.narrow-left, .narrow-right { display: none !important; }
@media (max-width: 1023px) { .narrow-left { display: inline-flex !important; } }
@media (max-width: 1279px) { .narrow-right { display: inline-flex !important; } }
.q-drawer { background: var(--aai-sidebar); }
.q-drawer .nicegui-drawer { padding: 0; gap: 0; }
.drawer-body { width: 100%; padding: 16px;
    gap: var(--aai-space-section) !important; }
.drawer-body > * { margin-top: 0; margin-bottom: 0; }
.q-expansion-item { width: 100%; }
.drawer-body .q-expansion-item > .q-expansion-item__container > .q-item {
    min-height: 20px; padding: 0; font-size: 14px; line-height: 20px;
    border-radius: var(--aai-radius-small);
}
.drawer-body .q-expansion-item > .q-expansion-item__container > .q-item
    > .q-item__section--avatar { min-width: 28px; padding-right: 8px; }
.drawer-body .q-item__section--side > .q-icon { font-size: 20px; }
.drawer-body .q-item__section--side { padding-left: 8px; }
.drawer-body .q-item__section--side.q-item__section--avatar { padding-left: 0; }
.drawer-body .q-item__label { line-height: 20px !important; }
.drawer-body .q-expansion-item__content { padding: 0; }
.drawer-body .nicegui-expansion-content { width: 100%; padding: 8px 0 0;
    gap: var(--aai-space-3); }
.drawer-body > .q-expansion-item > .q-expansion-item__container > .q-item
    .q-item__label:not(.q-item__label--caption) { font-weight: 600; }
.drawer-body .q-item__label--caption { color: var(--aai-muted);
    font-size: 12px; margin-top: 4px; }
.section-content { width: 100%; gap: var(--aai-space-3) !important; }
.sidebar-section { width: 100%; gap: var(--aai-space-2) !important; }
.sidebar-section > *, .section-content > * { margin-top: 0; margin-bottom: 0; }
.section-title, .subsection-title, .pane-title { margin: 0; color: var(--aai-text);
    font-size: 14px; font-weight: 600; line-height: 20px; }
.subsection { width: 100%; gap: var(--aai-space-1) !important; }
.subsection-group { width: 100%; gap: var(--aai-space-subsection) !important; }
.panel { width: 100%; border: 1px solid var(--aai-border);
    border-radius: var(--aai-radius-panel); box-shadow: none;
    padding: 16px; background: var(--aai-surface); }
.side-panel .panel { border: 0; padding: 0; background: transparent;
    gap: var(--aai-space-3); }
.start-view { max-width: 560px; margin: 8px auto 16px; width: 100%; }
.overlay-host { position: absolute; width: 0; height: 0; }
.q-menu, .q-dialog__inner > .q-card, .q-notification {
    border: 1px solid var(--aai-border); border-radius: var(--aai-radius-panel);
    box-shadow: 0 8px 24px rgb(38 52 69 / 12%);
}
.task-menu { max-width: calc(100vw - 32px) !important; overflow-x: hidden;
    box-sizing: border-box; }
.task-menu .q-item { min-width: 0; min-height: 36px; padding: 8px 12px; }
.task-menu .q-item__section { min-width: 0; }
.task-menu .q-item__label { white-space: normal; overflow-wrap: anywhere;
    line-height: 20px !important; }
.q-dialog__inner > .q-card { padding: 20px; gap: var(--aai-space-3); }
.dialog-title { font-size: 20px; line-height: 28px; font-weight: 600; }
.q-notification { background: var(--aai-surface) !important;
    color: var(--aai-text) !important; font-size: 14px; }
.q-notification__icon { color: var(--aai-muted); }
.q-notification__spinner { color: var(--aai-primary); }
.hunk-focus { outline: 2px solid var(--aai-primary);
    border-radius: var(--aai-radius-small); }
.work-view { height: calc(100vh - 104px); min-height: 420px; width: 100%;
    display: flex; flex-direction: column; gap: var(--aai-space-2); }
.toolbar { flex: 0 0 auto; min-height: 40px; flex-wrap: wrap !important;
    row-gap: var(--aai-space-2); }
.toolbar .q-checkbox__label { font-size: 12px; white-space: nowrap; }
.panes { flex: 1 1 auto; min-height: 0; width: 100%; display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    gap: var(--aai-space-3); }
.panes.single { grid-template-columns: minmax(0, 1fr); }
.pane { display: flex; flex-direction: column; min-height: 0; min-width: 0;
    background: var(--aai-surface); border: 1px solid var(--aai-border);
    border-radius: var(--aai-radius-panel); overflow: hidden; }
.pane-header { padding: 4px 12px; border-bottom: 1px solid var(--aai-border);
    min-height: 36px; flex: 0 0 auto; }
.pane-header .q-btn { font-size: 12px; }
.pane-body { flex: 1 1 auto; min-height: 0; overflow-y: auto;
    padding: 8px 12px; font-size: 14px; line-height: 24px; }
.pane-editor { flex: 1 1 auto; min-height: 0; display: flex; }
.pane-editor .q-field__inner, .pane-editor .q-field__control,
.pane-editor .q-field__control-container { height: 100%; }
.pane-editor textarea { height: 100% !important; padding: 12px !important;
    line-height: 24px; font-size: 14px; }
.editor-controls { flex: 0 0 auto; padding: 8px 12px;
    border-bottom: 1px solid var(--aai-border); gap: 8px; }
.editor-controls .media-controls { width: 100%; }
.editor-fragment-label { color: var(--aai-muted); font-size: 12px;
    line-height: 20px; }
.edit-list { display: flex; flex-direction: column; gap: 8px; }
.edit-list .q-textarea { width: 100%; }
.edit-list textarea { font-size: 14px; line-height: 24px; }
.segment-list { display: flex; flex-direction: column; gap: 8px; }
.seg { flex: 0 0 auto; padding: 0 8px; border-radius: var(--aai-radius-control); }
.seg.playing { background: var(--aai-playing); }
.seg-head { display: flex; align-items: center; gap: 8px; font-size: 12px;
    min-height: 24px; }
.seg-speaker { font-weight: 600; }
.seg-time { color: var(--aai-muted); font-variant-numeric: tabular-nums; }
.seg-actions { margin-left: auto; display: inline-flex; gap: 4px; opacity: 1; }
.seg-btn { border: 0; background: transparent;
    border-radius: var(--aai-radius-small); width: 24px; height: 24px;
    display: inline-flex; align-items: center; justify-content: center;
    color: var(--aai-primary); cursor: pointer; }
.seg-btn:hover { background: var(--aai-hover); }
.seg-btn .material-icons { font-size: 20px; }
.seg-text { white-space: pre-wrap; }
.seg-empty { color: var(--aai-muted); padding: 20px 4px; }
.diff-body { white-space: pre-wrap; }
del.diff-del { background: #fde2e1; color: #9b1c1c;
    text-decoration: line-through; text-decoration-color: rgb(155 28 28 / 45%);
    border-radius: var(--aai-radius-small); }
ins.diff-ins { background: #d9f2e1; color: #14532d; text-decoration: none;
    border-radius: var(--aai-radius-small); }
del.diff-del + ins.diff-ins { margin-left: 4px; }
.diff-rejected { background: var(--aai-hover);
    border-radius: var(--aai-radius-small); }
.diff-separator { color: var(--aai-muted); }
.hunk-actions { display: inline-flex; gap: 4px; margin: 0 4px;
    vertical-align: baseline; }
.hunk-btn { border: 1px solid var(--aai-border); background: var(--aai-surface);
    border-radius: var(--aai-radius-small); font-size: 12px; line-height: 20px;
    padding: 0 4px; color: var(--aai-primary); cursor: pointer; }
.hunk-btn:hover { background: var(--aai-hover); }
.review-bar { background: var(--aai-surface); border: 1px solid var(--aai-border);
    border-radius: var(--aai-radius-control); padding: 8px 12px;
    flex: 0 0 auto; flex-wrap: wrap; gap: 8px; }
.soft-disabled { opacity: .45; filter: grayscale(1); box-shadow: none !important;
    cursor: not-allowed !important; }
.soft-disabled .q-focus-helper, .soft-disabled .q-ripple { display: none !important; }
.history-item, .library-item { position: relative; cursor: pointer;
    border-radius: 0; padding: 8px 12px; width: 100%;
    min-height: 36px; background: var(--aai-hover); }
.history-item::before, .library-item::before {
    content: ''; position: absolute; left: 0; top: 0; bottom: 0;
    width: 1pt; background: transparent; pointer-events: none;
}
.history-item:hover::before, .library-item:hover::before,
.history-item:focus-visible::before, .library-item:focus-visible::before {
    background: var(--aai-primary);
}
.library-item > .q-focus-helper { opacity: 0 !important; }
.history-item.current, .library-item.current,
.history-item.current:hover, .library-item.current:hover {
    background: var(--aai-selected);
}
.history-item > .nicegui-column { flex: 1 1 auto; min-width: 0; overflow: hidden; }
.history-item .nicegui-column > * { max-width: 100%; }
.history-list, .library-list { width: 100%; gap: 8px !important; }
.library-group > .q-expansion-item__container > .q-item { align-items: flex-start;
    padding: 0 !important; border-radius: 0; }
.library-group > .q-expansion-item__container > .q-item
    .q-item__section--main { min-width: 0; }
.library-group .q-item__label { overflow-wrap: anywhere; }
.library-group .q-item__label--caption { margin-top: 4px; font-size: 14px;
    color: var(--aai-text); line-height: 20px !important; }
.library-group > .q-expansion-item__container > .q-item
    .q-item__label:not(.q-item__label--caption) { font-size: 12px;
    color: var(--aai-muted); }
.library-group .nicegui-expansion-content { padding: 4px 0 0;
    gap: 8px; }
.library-item .q-item__section { min-width: 0; }
.library-item .q-item__label { line-height: 20px !important; }
.help-dialog h4 { font-size: 16px; font-weight: 600; margin: 20px 0 8px;
    line-height: 24px; }
.help-dialog p { margin: 0 0 8px; line-height: 24px; }
.speaker-row { padding: 0; gap: 4px !important; }
.role-links { font-size: 12px; color: #8c9cad; gap: 12px; padding: 0; }
.role-link { cursor: pointer; }
.role-link:hover { color: var(--aai-primary); text-decoration: underline; }
.drop-zone { width: 100%; cursor: pointer;
    border-radius: var(--aai-radius-control); border-color: var(--aai-border); }
.drop-zone .q-uploader__header { display: none; }
.drop-zone .q-uploader__list { min-height: 88px; padding: 0; display: flex;
    flex-direction: column; justify-content: center; }
.drop-inner { width: 100%; align-items: center; justify-content: center;
    gap: 4px; padding: 12px; text-align: center; }
.drop-title { font-size: 14px; font-weight: 600; max-width: 100%; }
.drop-hint, .drop-progress { font-size: 12px; color: var(--aai-muted); }
.drop-progress { text-align: center; padding-top: 8px; }
audio.aai-player { display: none; }
.media-controls { display: flex; align-items: center; gap: 8px; min-width: 0;
    width: clamp(220px, 24vw, 360px); min-height: 36px;
    padding: 4px 8px; background: var(--aai-surface);
    border: 1px solid var(--aai-border); border-radius: var(--aai-radius-control); }
.media-play { display: inline-flex; justify-content: center; align-items: center;
    flex: 0 0 auto; width: 28px; height: 28px; padding: 0; border: 0;
    border-radius: var(--aai-radius-small); background: transparent;
    color: var(--aai-primary); cursor: pointer; }
.media-play:hover { background: var(--aai-hover); }
.media-play .material-icons { font-size: 20px; }
.media-seek { flex: 1 1 auto; min-width: 32px; width: 100%; height: 20px;
    appearance: none; background: transparent; cursor: pointer; }
.media-seek::-webkit-slider-runnable-track { height: 4px;
    background: var(--aai-border); border-radius: var(--aai-radius-small); }
.media-seek::-moz-range-track { height: 4px;
    background: var(--aai-border); border-radius: var(--aai-radius-small); }
.media-seek::-webkit-slider-thumb { appearance: none; width: 12px; height: 12px;
    margin-top: -4px; border: 0; border-radius: 50%; background: var(--aai-primary); }
.media-seek::-moz-range-thumb { width: 12px; height: 12px;
    border: 0; border-radius: 50%; background: var(--aai-primary); }
.media-controls button:disabled, .media-seek:disabled {
    opacity: .45; cursor: default;
}
.media-time { flex: 0 0 auto; color: var(--aai-muted); font-size: 12px;
    line-height: 20px; white-space: nowrap; font-variant-numeric: tabular-nums; }
.segment-player { width: 100%; }
.step-diff { max-height: 60vh; overflow-y: auto; font-size: 14px;
    line-height: 24px; }
@media (max-width: 760px) {
    .panes { grid-template-columns: minmax(0, 1fr); }
    .work-view { height: auto; }
    .pane { height: 70vh; }
    .toolbar .q-checkbox { display: none; }
    .player-box, .media-controls { width: 100%; }
}
@media (max-width: 480px) {
    .nicegui-content { padding: 8px; }
    .app-header { padding-left: 8px; padding-right: 8px; gap: 4px; }
    .app-header .q-btn:not(.q-btn--round) { padding: 4px; font-size: 12px; }
    .app-header .help-button { display: none !important; }
    .app-footer { gap: 8px; }
    .review-bar .q-btn { font-size: 12px; }
}
"""
