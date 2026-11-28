function drawGlobal() {
  const global = state.settings.global || {};
  const source = global.source || '';
  const cleanup = global.cleanup === 'true';
  const stabilize = global.stabilize === 'true';
  const expandOutpaint = global.expand_outpaint !== 'false';
  const colorize = global.colorize !== 'false';
  const upscale = global.upscale === 'true';
  const soundtrack = global.add_soundtrack === 'true';
  const noProcessing = !cleanup && !stabilize && !expandOutpaint && !colorize && !upscale && !soundtrack;
  const analysis = state.source_analysis || {};
  const sourceTone = source && !analysis.ready
    ? (analysis.message || 'Analyzing source material')
    : (state.source_monochrome ? 'Source looks black and white' : 'Source appears to contain colour');
  const progress = (state.phase_progress && state.phase_progress.global) || { percent: 0, label: 'Waiting' };

  document.getElementById('app').innerHTML = `
    <section class="card">
      <div class="global-top">
        <div>
          <p class="hero">AI Remaster Pipeline</p>
          <p>Choose the source material, then run or inspect each stage.</p>
        </div>
        <div class="actions compact-actions">
          <button type="button" onclick="saveProject()">Save</button>
          <button type="button" onclick="saveProjectAs()">Save As...</button>
          <button type="button" onclick="loadProject()">Load Project</button>
          <button type="button" onclick="clearOverview()">Clear</button>
        </div>
      </div>
      <img class="hero-logo" src="/media?path=assets/branding/arp-logo-wide.png" alt="ARP - AI Remaster Pipeline">
      ${overviewSourcePicker(source, global)}
      ${sourceAnalysisHtml(analysis)}
      ${overviewSectionPicker(global, source, state.source_playback || source)}
      ${workflowPickerHtml(cleanup, stabilize, expandOutpaint, colorize, upscale, soundtrack, sourceTone)}
      ${noProcessing ? '<div class="inline-warning"><strong>No processing stages selected.</strong> Choose at least one workflow step, otherwise Run Whole Remaster has nothing to do.</div>' : ''}
      <div id="overviewFilmstrip">${overviewFilmstripInner()}</div>
      <div id="overviewSourceInfo">${sourceInfoHtml(state.source_info || {})}</div>
      <div id="overviewPipelineProgress">${progressHtml(progress.percent, progress.label)}</div>
      ${overviewActions()}
      <div id="overviewProgressTable">${overviewProgressTable()}</div>
    </section>
  `;

  document.getElementById('globalSource').addEventListener('change', saveGlobal);
  document.getElementById('globalCleanup').addEventListener('change', saveGlobalPipelineOptions);
  document.getElementById('globalStabilize').addEventListener('change', saveGlobalPipelineOptions);
  document.getElementById('globalExpandOutpaint').addEventListener('change', saveGlobalPipelineOptions);
  document.getElementById('globalColorize').addEventListener('change', saveGlobalPipelineOptions);
  document.getElementById('globalUpscale').addEventListener('change', saveGlobalPipelineOptions);
  document.getElementById('globalSoundtrack').addEventListener('change', saveGlobalPipelineOptions);
  bindOverviewSectionControls();
}

function workflowPickerHtml(cleanup, stabilize, expandOutpaint, colorize, upscale, soundtrack, sourceTone) {
  return `
    <div class="workflow-list">
      ${workflowOptionHtml({
        id: 'globalCleanup',
        checked: cleanup,
        icon: 'cleanup',
        title: 'Clean Up',
        body: 'Run optional DeVignette and masked ProPainter AI DeScratch, then optionally use the LTX 2.3 Dearchive LoRA before any framing or colour work. Output keeps the source frame rate and resolution.',
      })}
      ${workflowOptionHtml({
        id: 'globalStabilize',
        checked: stabilize,
        icon: 'stabilize',
        title: 'Stabilize',
        body: 'Remove gate weave, frame jitter, and unwanted rotation per shot before outpainting and colour propagation. Shot cuts reset motion tracking.',
      })}
      ${workflowOptionHtml({
        id: 'globalExpandOutpaint',
        checked: expandOutpaint,
        icon: 'wide',
        title: 'Expand using Outpainting',
        body: 'Extend the frame to the chosen aspect ratio before the rest of the pipeline runs. Skip this when the source is already framed the way you want.',
      })}
      ${workflowOptionHtml({
        id: 'globalColorize',
        checked: colorize,
        icon: 'colour',
        title: 'Colorize',
        body: 'Detect shots, make reference frames, and colorize the video before recomposition.',
        note: sourceTone,
      })}
      ${workflowOptionHtml({
        id: 'globalSoundtrack',
        checked: soundtrack,
        icon: 'audio',
        title: 'Create Audio Track',
        body: 'Generate a musical score and/or synchronized sound effects for a silent film, after recomposition and before upscaling. Defaults off when the source already has audio.',
      })}
      ${workflowOptionHtml({
        id: 'globalUpscale',
        checked: upscale,
        icon: 'upscale',
        title: 'Upscale',
        body: 'Run the selected AI video upscaler after recomposition, or directly on the selected source section if no earlier processing is selected.',
      })}
    </div>
  `;
}

function workflowOptionHtml(item) {
  return `
    <label class="workflow-option ${item.checked ? 'is-on' : ''}" for="${item.id}">
      <input id="${item.id}" type="checkbox" ${item.checked ? 'checked' : ''}>
      <span class="workflow-thumb workflow-${item.icon}" aria-hidden="true"></span>
      <span class="workflow-copy">
        <strong>${esc(item.title)}</strong>
        <span>${esc(item.body)}</span>
        ${item.note ? `<em>${esc(item.note)}</em>` : ''}
      </span>
    </label>
  `;
}

function sourceAnalysisHtml(analysis) {
  if (!analysis || !analysis.message || analysis.ready) return '<div id="overviewSourceAnalysis"></div>';
  const percent = Math.max(1, Math.min(100, Number(analysis.percent || 1)));
  return `
    <div id="overviewSourceAnalysis" class="inline-warning">
      <strong>${esc(analysis.message)}</strong>
      ${progressHtml(percent, percent + '%')}
    </div>
  `;
}

function overviewSourcePicker(source, global) {
  const sequence = state.source_sequence || {};
  const sequenceFps = sequence.fps || global.source_sequence_fps || '24';
  const shortName = value => String(value || '').split(/[\\/]/).pop();
  const sequenceSummary = sequence.count
    ? `<p class="source-sequence-summary"><strong>${sequence.count} images</strong> (${esc((sequence.formats || []).join(', '))}), naturally sorted from <span title="${esc(sequence.first || '')}">${esc(shortName(sequence.first))}</span> to <span title="${esc(sequence.last || '')}">${esc(shortName(sequence.last))}</span>.</p>`
    : '';
  return `
    <label>Source material</label>
    <div class="field-row">
      <input id="globalSource" value="${esc(source)}">
      <button type="button" onclick="browseGlobalSource()">Browse…</button>
    </div>
    <div class="source-sequence-controls">
      <label for="globalSequenceFps">Image sequence FPS</label>
      <input id="globalSequenceFps" type="number" min="1" max="240" step="0.001" value="${esc(sequenceFps)}" ${sequence.count ? 'onchange="saveSourceSequenceFps()"' : ''}>
      <span>Select one video, or multiple PNG, BMP, JPG, DPX, TIFF, or WebP images.</span>
    </div>
    ${sequenceSummary}
  `;
}

function overviewFilmstrip() {
  const inner = overviewFilmstripInner();
  return inner ? `<div class="filmstrip">${inner}</div>` : '';
}

function overviewFilmstripInner() {
  const thumbs = (state.source_previews || [])
    .map(path => `<img src="${media(path)}" alt="">`)
    .join('');
  return thumbs ? `<div class="filmstrip">${thumbs}</div>` : '';
}

function overviewSectionPicker(global, source, playbackSource) {
  const start = Number(global.section_start || 0);
  const duration = parseDuration((state.source_info && state.source_info.duration) || '0');
  const end = Number(global.section_end || duration || 0);
  const fpsText = (state.source_info && (state.source_info.fps || state.source_info.frame_rate)) || '';
  const fps = Math.max(1, Number(String(fpsText).split(' ')[0]) || 24);
  const sliderMax = Math.max(duration, end, 1);
  const frameStep = String(1 / fps);
  return `
    <div class="section-picker">
      ${source ? `<video id="sourceSectionVideo" class="section-video" src="${media(playbackSource)}" controls preload="metadata"></video>` : ''}
      <div class="editor-controls">
        <div>
          <label>Start: <span id="sectionStartLabel">${formatSeconds(start)}</span></label>
          <div class="frame-nudge-row">
            <input id="sectionStart" type="range" min="0" max="${sliderMax}" step="${frameStep}" value="${start}" data-fps="${fps}">
            <button type="button" class="frame-nudge" onclick="nudgeSectionBoundary('start',-1)">−1</button>
            <button type="button" class="frame-nudge" onclick="nudgeSectionBoundary('start',1)">+1</button>
          </div>
        </div>
        <div>
          <label>End: <span id="sectionEndLabel">${end ? formatSeconds(end) : 'End'}</span></label>
          <div class="frame-nudge-row">
            <input id="sectionEnd" type="range" min="0" max="${sliderMax}" step="${frameStep}" value="${end || duration || 0}" data-fps="${fps}">
            <button type="button" class="frame-nudge" onclick="nudgeSectionBoundary('end',-1)">−1</button>
            <button type="button" class="frame-nudge" onclick="nudgeSectionBoundary('end',1)">+1</button>
          </div>
        </div>
      </div>
      <div class="shot-tools">
        <button type="button" onclick="markSourceSection('start')">Mark Start</button>
        <button type="button" onclick="markSourceSection('end')">Mark End</button>
      </div>
    </div>
  `;
}

function bindOverviewSectionControls() {
  const start = document.getElementById('sectionStart');
  const end = document.getElementById('sectionEnd');
  if (start) start.addEventListener('input', () => document.getElementById('sectionStartLabel').textContent = formatSeconds(start.value));
  if (end) end.addEventListener('input', () => document.getElementById('sectionEndLabel').textContent = formatSeconds(end.value));
  if (start) start.addEventListener('change', () => saveGlobalSection('start'));
  if (end) end.addEventListener('change', () => saveGlobalSection('end'));
}

function overviewActions() {
  return `
    <div class="actions">
      <button class="primary" onclick="runAll()">Run Whole Remaster</button>
      <button class="warn" onclick="stopRun()" ${state.running ? '' : 'disabled'}>Stop</button>
    </div>
    <p class="shot-empty">Safe to rerun: completed work is reused when its effective inputs are unchanged. Changed settings, source files, masks, prompts, guides, or upstream outputs invalidate only the affected phase and its downstream results. A phase with Force enabled always reruns.</p>
  `;
}

function overviewProgressTable() {
  const rows = state.progress.map(progressRow => {
    const sp = stageProgressByTitle(progressRow.stage);
    return `
      <tr>
        <td>${progressRow.stage}</td>
        <td class="status-${progressRow.status.toLowerCase()}">${progressRow.status}</td>
        <td>${progressHtml(sp.percent, sp.label)}</td>
        <td>${esc(progressRow.latest)}</td>
      </tr>
    `;
  }).join('');

  return `
    <table>
      <tr><th>Stage</th><th>Status</th><th>Progress</th><th>Latest output</th></tr>
      ${rows}
    </table>
  `;
}
