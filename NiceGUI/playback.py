"""Shared browser audio controls for a recording and its transcript fragments."""

from __future__ import annotations


def controls_html(start_ms: int | None = None, end_ms: int | None = None) -> str:
    """Return static, keyboard-accessible controls for the shared audio element."""
    attributes = ""
    label = "Позиция в записи"
    if start_ms is not None or end_ms is not None:
        if start_ms is None or end_ms is None:
            raise ValueError("Both fragment boundaries are required")
        start, end = int(start_ms), int(end_ms)
        if start < 0 or end <= start:
            raise ValueError("A fragment must have a positive duration")
        attributes = f' data-start="{start}" data-end="{end}"'
        label = "Позиция во фрагменте"
    return (
        f'<div class="media-controls"{attributes}>'
        '<button type="button" class="media-play" aria-label="Воспроизвести" '
        'title="Воспроизвести" disabled><span class="material-icons" '
        'aria-hidden="true">play_arrow</span></button>'
        f'<input type="range" class="media-seek" aria-label="{label}" '
        'min="0" max="0" step="0.1" value="0" disabled>'
        '<span class="media-time" aria-live="off">0:00 / 0:00</span></div>'
    )


PLAYER_JS = """
<script>
(() => {
  const player = () => document.querySelector('audio.aai-player');
  const isPlayer = (node) =>
    node instanceof HTMLAudioElement && node.classList.contains('aai-player');
  const states = new WeakMap();
  const clamp = (value, from, to) => Math.max(from, Math.min(to, value));
  const same = (left, right) => (!left && !right) || Boolean(left && right
    && left.from === right.from && left.to === right.to);
  const stateFor = (audio) => {
    if (!states.has(audio))
      states.set(audio, {source: '', currentSrc: '', range: null});
    const state = states.get(audio);
    const source = audio.getAttribute('src');
    const key = source ? new URL(source, document.baseURI).href : '';
    if (state.source !== key) {
      state.source = key;
      state.currentSrc = '';
      state.range = null;
    }
    return state;
  };
  const rangeFor = (control) => control.hasAttribute('data-start') ? {
    from: Number(control.dataset.start) / 1000,
    to: Number(control.dataset.end) / 1000,
  } : null;
  const boundsFor = (audio, range) => {
    const duration = Number.isFinite(audio.duration) ? audio.duration : 0;
    return range ? {
      from: clamp(range.from, 0, duration),
      to: clamp(range.to, 0, duration),
    } : {from: 0, to: duration};
  };
  const format = (seconds) => {
    const total = Math.max(0, Math.floor(seconds || 0));
    const hours = Math.floor(total / 3600);
    const minutes = Math.floor(total / 60) % 60;
    const rest = String(total % 60).padStart(2, '0');
    return hours ? `${hours}:${String(minutes).padStart(2, '0')}:${rest}`
      : `${minutes}:${rest}`;
  };
  const sync = (audio = player()) => {
    if (!audio) return;
    const state = stateFor(audio);
    const ready = Boolean(audio.getAttribute('src')) && audio.readyState >= 1
      && Number.isFinite(audio.duration) && audio.duration > 0;
    document.querySelectorAll('.media-controls').forEach((control) => {
      const range = rangeFor(control);
      const bounds = boundsFor(audio, range);
      const length = Math.max(0, bounds.to - bounds.from);
      const position = clamp(audio.currentTime - bounds.from, 0, length);
      const active = !audio.paused && (!range || same(range, state.range));
      const play = control.querySelector('.media-play');
      if (play) {
        const text = active ? 'Пауза' : 'Воспроизвести';
        play.setAttribute('aria-label', text);
        play.title = text;
        play.querySelector('.material-icons').textContent =
          active ? 'pause' : 'play_arrow';
      }
      control.querySelectorAll('button, input').forEach((node) => {
        node.disabled = !ready || length <= 0;
      });
      const seek = control.querySelector('.media-seek');
      if (seek) {
        seek.max = String(length);
        seek.value = String(position);
        seek.setAttribute('aria-valuetext', `${format(position)} из ${format(length)}`);
      }
      const time = control.querySelector('.media-time');
      if (time) time.textContent = `${format(position)} / ${format(length)}`;
    });
    document.querySelectorAll('.seg[data-start][data-end]').forEach((segment) => {
      const active = same(rangeFor(segment), state.range);
      segment.classList.toggle('playing', active);
      const button = segment.querySelector('[data-act=play]');
      if (!button) return;
      const playing = active && !audio.paused;
      const text = playing ? 'Пауза' : 'Прослушать реплику';
      button.setAttribute('aria-label', text);
      button.title = text;
      const icon = button.querySelector('.material-icons');
      if (icon) icon.textContent = playing ? 'pause' : 'play_arrow';
    });
  };
  const seekTo = (audio, time, range) => {
    stateFor(audio).range = range;
    const bounds = boundsFor(audio, range);
    const position = clamp(time, bounds.from, bounds.to);
    if (Math.abs(audio.currentTime - position) > 0.001) audio.currentTime = position;
    sync(audio);
  };
  const play = (audio) => {
    const result = audio.play();
    if (result) result.catch(() => sync(audio));
    sync(audio);
  };
  window.aaiPlaySegment = (start, end, segment) => {
    const audio = player();
    if (!audio || !audio.getAttribute('src')) return false;
    if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start)
      return false;
    const range = {from: start / 1000, to: end / 1000};
    const state = stateFor(audio);
    if (same(range, state.range) && !audio.paused) {
      audio.pause();
      sync(audio);
      return true;
    }
    const bounds = boundsFor(audio, range);
    const resume = same(range, state.range) && audio.currentTime >= bounds.from
      && audio.currentTime < bounds.to - 0.05;
    seekTo(audio, resume ? audio.currentTime : bounds.from, range);
    play(audio);
    return true;
  };
  document.addEventListener('click', (event) => {
    const button = event.target.closest('.media-play');
    if (!button || button.disabled) return;
    const control = button.closest('.media-controls');
    const audio = player();
    if (!control || !audio || !audio.getAttribute('src')) return;
    const range = rangeFor(control);
    if (range) {
      window.aaiPlaySegment(range.from * 1000, range.to * 1000, null);
    } else if (!audio.paused) {
      audio.pause();
      sync(audio);
    } else {
      const position = audio.ended ? 0 : audio.currentTime;
      seekTo(audio, position, null);
      play(audio);
    }
  });
  document.addEventListener('input', (event) => {
    const seek = event.target.closest('.media-seek');
    const audio = player();
    if (!seek || seek.disabled || !audio) return;
    const range = rangeFor(seek.closest('.media-controls'));
    const bounds = boundsFor(audio, range);
    seekTo(audio, bounds.from + Number(seek.value), range);
  });
  const onAudioEvent = (event) => {
    const audio = event.target;
    if (!isPlayer(audio)) return;
    const state = stateFor(audio);
    if (event.type === 'loadstart' || event.type === 'emptied'
      || (event.type === 'loadedmetadata' && state.currentSrc !== audio.currentSrc)) {
      state.range = null;
    }
    if (event.type === 'loadedmetadata') state.currentSrc = audio.currentSrc;
    const range = state.range;
    if (range && audio.readyState >= 1) {
      const bounds = boundsFor(audio, range);
      if (event.type === 'seeking') {
        const position = clamp(audio.currentTime, bounds.from, bounds.to);
        if (Math.abs(audio.currentTime - position) > 0.001)
          audio.currentTime = position;
      }
      if (audio.currentTime >= bounds.to) {
        audio.pause();
        if (audio.currentTime > bounds.to + 0.001) audio.currentTime = bounds.to;
      }
    }
    sync(audio);
  };
  for (const name of ['loadstart', 'loadedmetadata', 'durationchange', 'emptied',
    'timeupdate', 'seeking', 'seeked', 'play', 'pause', 'ended', 'error']) {
    document.addEventListener(name, onAudioEvent, true);
  }
  new MutationObserver((records) => {
    const addedControls = records.some((record) => Array.from(record.addedNodes)
      .some((node) => node instanceof Element && (node.matches('.media-controls, .seg')
        || node.querySelector('.media-controls, .seg'))));
    if (addedControls) sync();
  }).observe(document.body, {childList: true, subtree: true});
  sync();
})();
</script>
"""
