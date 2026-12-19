let recompMaskFrame = 0;
let recompColorFrame = 0;

function drawRecomp() {
  const st = stage('recomp');
  const s = settings('recomp');
  const expected = (state.expected_outputs && state.expected_outputs.recomp) || [];
  const sp = stageProgress('recomp');

  document.getElementById('app').innerHTML = `
    <div class="editor-page">
      <section class="card">
        <h2>${st.title}</h2>
        <p>${st.description}</p>
        ${progressHtml(sp.percent, sp.label)}
        ${recompLayerSummary(s)}
        ${recompPathFields(st)}
        <h3>Blend Parameters</h3>
        ${referenceLuminanceStatusHtml()}
        ${recompControlFields(st)}
        ${shotOutputList(expected, null)}
        ${stageCheckboxes(s)}
        <div class="actions">
          <button class="primary" onclick="runStage('recomp')" ${state.running ? 'disabled' : ''}>Run Recomposition</button>
          <button class="warn" onclick="stopRun()" ${state.running ? '' : 'disabled'}>Stop</button>
        </div>
        <div class="command" id="cmd"></div>
      </section>
      <section class="card editor-viewer">
        <h2>Live Composite Preview</h2>
        ${liveCompositeHtml(s)}
        ${layerPreviewHtml(s)}
        ${recompTimelineHtml()}
      </section>
    </div>
  `;

  bindStageFields('recomp');
  wireEditorVideo();
  showCommand('recomp');
}

function recompLayerSummary(s) {
  const outpaintFallback = s.outpainted_video ? 'Outpainted video not set' : 'N/A - colourisation-only workflow';
  return `
    <div class="layer-grid">
      ${recompLayerItem('Top layer - Color blend', s.colorized_video, 'Colorized video not set')}
      ${recompLayerItem('Middle layer', s.source, 'Original source not set')}
      ${recompLayerItem('Bottom layer', s.outpainted_video, outpaintFallback)}
    </div>
  `;
}

function recompLayerItem(label, path, fallback, saveTitle = 'Save this layer as...') {
  return `
    <div class="layer-item">
      <span>${esc(label)}</span>
      <div class="layer-file-row">
        <strong>${esc(path || fallback)}</strong>
        <button
          class="icon-button inline"
          type="button"
          title="${esc(saveTitle)}"
          onclick="exportMedia(${jsArg(path)})"
          ${path ? '' : 'disabled'}
        >&#128190;</button>
      </div>
    </div>
  `;
}

function recompPathFields(st) {
  return ['compute', 'outpainted_video', 'source', 'colorization_method', 'colorized_video']
    .map(key => fieldHtml(st, st.fields.find(f => f[0] === key)))
    .join('');
}

function recompControlFields(st) {
  const hasOutpainted = !!settings('recomp').outpainted_video;
  const controls = [
    ...(hasOutpainted ? ['feather_pixels', 'native_source_resolution'] : []),
    'saturation',
    'temperature',
    'color_opacity',
    'color_luminance',
    'reference_luminance_match',
    'reference_luminance_strength',
    'encoder',
  ];
  return `
    <div class="editor-controls">
      ${controls.map(key => `<div>${fieldHtml(st, st.fields.find(f => f[0] === key))}</div>`).join('')}
    </div>
  `;
}

function referenceLuminanceStatusHtml() {
  const s = settings('recomp');
  if (s.reference_luminance_match !== 'true') {
    if (colorLuminanceShare(s) > 0) {
      return '<p class="shot-empty">Reference luminance matching is off; broad brightness follows the colour layer by the chosen share.</p>';
    }
    return '<p class="shot-empty">Reference luminance matching is off; the original monochrome luminance will be retained exactly.</p>';
  }
  const analysis = state.reference_luminance || {};
  if (analysis.error) return `<p class="warning">Reference luminance analysis: ${esc(analysis.error)}</p>`;
  const count = Number(analysis.matched_shots || 0);
  if (!count) return '<p class="shot-empty">Reference luminance matching will activate when the shot manifest contains approved colour references.</p>';
  return `<p class="shot-empty">${count} shot${count === 1 ? '' : 's'} matched. Each shot uses one fixed tonal curve to prevent exposure flicker.</p>`;
}

function recompLayerToggles() {
  return `
    <div class="checks layer-toggles">
      <label><input type="checkbox" id="showLayerColor" checked onchange="updateRecompPreview()">Color</label>
      <label><input type="checkbox" id="showLayerOriginal" checked onchange="updateRecompPreview()">Original</label>
      <label><input type="checkbox" id="showLayerOutpaint" checked onchange="updateRecompPreview()">Outpainted</label>
    </div>
  `;
}

function recompTimelineHtml() {
  return `
    <div class="timeline">
      <input id="recompScrub" type="range" min="0" max="1000" value="0" oninput="scrubEditorVideo(this.value)">
      <p class="shot-empty">Use the checkboxes below to inspect the contribution of each layer.</p>
      ${recompLayerToggles()}
    </div>
  `;
}

function drawOutput() {
  const expected = (state.expected_outputs && state.expected_outputs.output) || [];
  const path = expected[0] || settings('recomp').output || '';
  const selected = state.output_selection || {};

  document.getElementById('app').innerHTML = `
    <section class="card editor-viewer">
      <h2>Output</h2>
      ${path ? outputVideoHtml(path, selected) : '<p class="shot-empty">Run a selected workflow step to create an output movie.</p>'}
    </section>
  `;
}

function outputVideoHtml(path, selected = {}) {
  const label = selected.label || 'Selected output';
  return `
    <video src="${media(path)}" controls preload="metadata"></video>
    <h3>${esc(label)}</h3>
    <ul class="output-list"><li>${esc(path)}</li></ul>
  `;
}

function drawUpscale() {
  const st = stage('upscale');
  const s = settings('upscale');
  const expected = (state.expected_outputs && state.expected_outputs.upscale) || [];
  const preview = state.upscale_preview || {};
  const sp = stageProgress('upscale');

  document.getElementById('app').innerHTML = `
    <div class="editor-page">
      <section class="card">
        <h2>${st.title}</h2>
        <p>${st.description}</p>
        ${progressHtml(sp.percent, sp.label)}
        ${upscaleInputSummary(s)}
        ${upscaleMainFields(st)}
        ${shotOutputList(expected, null)}
        ${stageCheckboxes(s)}
        <div class="actions">
          <button type="button" onclick="generateUpscalePreview()" ${state.running ? 'disabled' : ''}>Generate Preview</button>
          <button class="primary" onclick="runStage('upscale')" ${state.running ? 'disabled' : ''}>Run Upscaling</button>
          <button class="warn" onclick="stopRun()" ${state.running ? '' : 'disabled'}>Stop</button>
        </div>
        <div class="command" id="cmd"></div>
      </section>
      <section class="card editor-viewer">
        <h2>${esc(preview.title || 'Upscale Preview')}</h2>
        ${upscaleComparisonHtml(s, preview)}
        ${upscaleSaveRows(s, preview)}
      </section>
    </div>
    ${upscaleShotBreakdownHtml(s)}
  `;

  bindStageFields('upscale');
  if (upscaleAutoTargetSize()) {
    const targetFields = document.querySelectorAll('[data-field="target_width"], [data-field="target_height"]');
    if (state.upscale_auto_target) {
      targetFields.forEach(el => { el.disabled = true; });
    } else if (targetFields.length) {
      // The FlashVSR input (e.g. the recomposition) has not been rendered yet.
      const label = targetFields[0].previousElementSibling;
      const anchor = label && label.tagName === 'LABEL' ? label : targetFields[0];
      const note = settings('upscale').cq_finish === 'none'
        ? 'The output is CQ’s working size; these fields show it once the upscale input exists.'
        : 'Auto target size is set once the upscale input exists; until then these values are used.';
      anchor.insertAdjacentHTML('beforebegin', `<p class="shot-empty">${note}</p>`);
    }
  }
  bindUpscaleComparison();
  bindUpscaleShotComparisons();
  bindCqLookThumbs();
  showCommand('upscale');
}

function upscaleMainFields(st) {
  const method = settings('upscale').method || 'flashvsr';
  const fieldKeys = ['method'];
  let backend = method;
  if (method === 'ltx25cq') {
    // The CQ Enhancer restores at 720p; its finishing upscaler's own settings follow.
    backend = settings('upscale').cq_finish || 'flashvsr';
    fieldKeys.push(
      'cq_finish', 'cq_base', 'cq_sampling', 'cq_short_edge', 'cq_frame_rate', 'cq_colour', 'cq_fade_follow', 'cq_guide_strength',
      'cq_lora_strength', 'cq_chunk_seconds', 'cq_continuity', 'cq_seed', 'cq_prompt',
    );
  }
  fieldKeys.push(...upscaleBackendFieldKeys(backend));
  fieldKeys.push('blend_strength');
  // Auto target size multiplies FlashVSR's input by its scale, so it only applies when FlashVSR delivers.
  if (backend === 'flashvsr') fieldKeys.push('auto_target_size');
  // FlashVSR+ sizes its own resumable chunks (flashvsrplus_chunk_seconds); overlap is the warm-up before a mid-shot join.
  fieldKeys.push('target_width', 'target_height');
  if (backend !== 'flashvsrplus') fieldKeys.push('chunk_seconds');
  fieldKeys.push('overlap_frames', 'preview_seconds');
  return fieldKeys
    .map(key => fieldHtml(st, st.fields.find(f => f[0] === key)))
    .join('');
}

function upscaleAutoTargetSize() {
  const s = settings('upscale');
  const backend = s.method === 'ltx25cq' ? (s.cq_finish || 'flashvsr') : (s.method || 'flashvsr');
  // With no finishing upscaler the CQ render is delivered as-is, so its size is the target.
  return backend === 'none' || (backend === 'flashvsr' && String(s.auto_target_size) === 'true');
}

function upscaleBackendFieldKeys(backend) {
  if (backend === 'lanczos' || backend === 'none') return [];
  if (backend === 'ltx25') {
    return [
      'ltx25_source_fidelity', 'ltx25_lora_strength', 'ltx25_guidance_scale', 'ltx25_seed',
      'ltx25_prompt', 'ltx25_negative_prompt',
    ];
  }
  if (backend === 'flashvsrplus') {
    return [
      'flashvsrplus_mode', 'flashvsrplus_color_fix', 'flashvsrplus_temporal_compression',
      'flashvsrplus_chunk_seconds', 'flashvsrplus_snap_to_cuts', 'flashvsrplus_blend_seconds', 'flashvsrplus_decode_every',
      'flashvsrplus_cache_offload', 'flashvsrplus_fast_encode', 'flashvsrplus_seed',
    ];
  }
  if (backend === 'seedvr2') {
    return [
      'seedvr2_model', 'seedvr2_batch_size', 'seedvr2_color_correction',
      'seedvr2_input_noise_scale', 'seedvr2_latent_noise_scale',
      'seedvr2_tiled_vae', 'seedvr2_vae_tile_size', 'seedvr2_vae_tile_overlap',
      'seedvr2_preserve_vram', 'seedvr2_cache_model',
      'seedvr2_blocks_to_swap', 'seedvr2_offload_io_components', 'seedvr2_seed',
    ];
  }
  return [
    'flashvsr_model', 'flashvsr_mode', 'flashvsr_scale',
    'flashvsr_pre_downscale',
    'flashvsr_tiled_dit', 'flashvsr_tile_size', 'flashvsr_tile_overlap',
    'flashvsr_vae_tile_multiplier',
    'flashvsr_local_range', 'flashvsr_sparse_ratio', 'flashvsr_kv_ratio',
    'flashvsr_color_fix', 'flashvsr_tiled_vae', 'flashvsr_unload_dit',
    'flashvsr_seed',
  ];
}

function upscaleInputSummary(s) {
  const source = (state.upscale_preview && state.upscale_preview.source) || s.input_video || '';
  const label = (state.output_selection && state.output_selection.kind || '').startsWith('recomposed')
    ? 'Recomposition output'
    : 'Selected source or source section';
  return `
    <div class="layer-item">
      <span>Input source</span>
      <strong>${esc(source || 'Choose source material on the Overview page')}</strong>
      <p class="shot-empty">${esc(label)} is selected automatically from the active workflow.</p>
    </div>
  `;
}

function upscaleSaveRows(s, preview) {
  const output = preview.exists === 'true' ? preview.output : '';
  const cq = s.method === 'ltx25cq' ? (preview.cq || '') : '';
  if (!output && !cq) return '';
  const label = preview.kind === 'output' ? 'Upscaled output' : 'Upscale preview';
  return `
    <div class="layer-grid">
      ${output ? recompLayerItem(label, output, '', 'Save this video as...') : ''}
      ${cq ? recompLayerItem('CQ Enhancer render', cq, '', 'Save this video as...') : ''}
    </div>
  `;
}

function upscaleComparisonHtml(s, preview) {
  const before = preview.source || s.input_video || '';
  const after = preview.exists === 'true' ? preview.output : '';
  const cq = s.method === 'ltx25cq' ? (preview.cq || '') : '';
  if (!before) return '<p class="shot-empty">Choose a source on the Overview page, then enable Upscale.</p>';
  const inputLabel = (state.output_selection && state.output_selection.kind || '').startsWith('recomposed') ? 'Recomposition' : 'Input';
  if (cq) {
    // With no finisher, the delivered output is the CQ render (after any per-shot blend).
    if (s.cq_finish === 'none') {
      return videoComparisonHtml('upscaleCqCompareSlider', before, after || cq, inputLabel, 'CQ Enhancer');
    }
    // CQ restores, then its finisher upscales: compare each pass against what it was given.
    const finish = upscaleMethodLabel(s.cq_finish || 'flashvsr');
    return `
      <h3>CQ Enhancer</h3>
      ${videoComparisonHtml('upscaleCqCompareSlider', before, cq, inputLabel, 'CQ Enhancer')}
      <h3>${esc(finish)}</h3>
      ${after
        ? videoComparisonHtml('upscaleCompareSlider', cq, after, 'CQ Enhancer', finish)
        : `<p class="shot-empty">${state.running ? `Waiting for ${esc(finish)} to finish.` : `${esc(finish)} has not finished this ${preview.kind === 'output' ? 'output' : 'preview'} yet.`}</p>`}
    `;
  }
  if (!after) {
    return `
      <video src="${media(before)}" controls preload="metadata"></video>
      <p class="shot-empty">Generate a preview to compare ${upscaleMethodLabel(s.method)} output against the input.</p>
    `;
  }
  return videoComparisonHtml('upscaleCompareSlider', before, after, 'Before', 'After');
}

function videoComparisonHtml(sliderId, before, after, beforeLabel, afterLabel) {
  return `
    <div class="comparison-player">
      <video class="compare-before" src="${media(before)}" controls preload="metadata"></video>
      <video class="compare-after" src="${media(after)}" muted preload="metadata"></video>
      <div class="compare-after-mask" style="width:50%"></div>
      <div class="compare-handle" style="left:50%"></div>
    </div>
    <input id="${sliderId}" class="compare-slider" type="range" min="0" max="100" value="50" aria-label="${esc(beforeLabel)} ${esc(afterLabel)} split">
    <div class="source-info">
      <div><span>${esc(beforeLabel)}</span><strong>${esc(before)}</strong></div>
      <div><span>${esc(afterLabel)}</span><strong>${esc(after)}</strong></div>
    </div>
  `;
}

function bindUpscaleComparison() {
  bindVideoComparison('upscaleCqCompareSlider');
  bindVideoComparison('upscaleCompareSlider');
}

function upscaleMethodLabel(method) {
  if (method === 'ltx25cq') return 'LTX 2.5 CQ Enhancer';
  if (method === 'ltx25') return 'LTX 2.5';
  if (method === 'seedvr2') return 'SeedVR2';
  return 'FlashVSR';
}

function upscaleShotBreakdownHtml(s) {
  const view = state.shot_views || {};
  const rows = view.upscale || [];
  const manifest = view.upscale_manifest || '';
  if (!rows.length || !manifest) {
    return '<section class="card upscale-shot-panel"><div class="inline-warning">Run Shot Detection to set different AI upscale strengths by shot.</div></section>';
  }
  const defaultStrength = Math.max(0, Math.min(100, Number(s.blend_strength || 100)));
  return `
    <section class="card upscale-shot-panel">
      <div class="upscale-shot-heading">
        <div>
          <h2>Per-shot Upscale</h2>
          <p class="shot-empty">Set the restoration strength for each shot, then drag its comparison slider to inspect the latest render against the input. Lower values retain more conventionally resized source detail and original motion blur.</p>
        </div>
        <div class="comparison-key" aria-label="Comparison key"><span>Before</span><span>Rendered</span></div>
      </div>
      <div class="upscale-shot-list">
      ${rows.map(row => {
        const inherited = String(row.upscale_strength || '').trim() === '';
        const value = inherited ? defaultStrength : Math.max(0, Math.min(100, Number(row.upscale_strength)));
        const transition = String(row.fade_to_next || '').toLowerCase() === 'true'
          ? `Tween ${esc(row.crossfade_seconds || '0')}s to next shot`
          : 'Cut to next shot strength';
        const thumb = row.source_reference && row.source_reference_mtime
          ? media(row.source_reference) + '&t=' + row.source_reference_mtime
          : '';
        return `
          <article class="upscale-shot-card">
            <div class="upscale-shot-comparison" data-upscale-shot-comparison data-index="${row.index}" data-time="${row.selected_time}">
              <div class="comparison-player">
                ${thumb ? `<img class="compare-before" src="${thumb}" alt="Shot ${row.index + 1} input">` : '<div class="compare-before upscale-shot-missing">Loading input frame...</div>'}
                <img class="compare-after hidden" alt="Shot ${row.index + 1} rendered output">
                <div class="compare-after-mask" style="width:50%"></div>
                <div class="compare-handle" style="left:50%"></div>
                <div class="upscale-comparison-status">Loading comparison...</div>
              </div>
              <input id="shotCompareSlider_${row.index}" class="compare-slider" type="range" min="0" max="100" value="50" aria-label="Shot ${row.index + 1} before and after split" disabled>
              <div class="upscale-compare-labels"><span>Input</span><span>Latest upscale</span></div>
            </div>
            <div class="upscale-shot-controls">
              <div class="upscale-shot-title">
                <div><strong>Shot ${row.index + 1}</strong><small>${esc(row.start_label)}–${esc(row.end_label)} · ${transition}</small></div>
                <span class="upscale-strength-readout"><output>${value}</output>%</span>
              </div>
              <label for="shotStrength_${row.index}">AI upscale strength</label>
              <input id="shotStrength_${row.index}" class="upscale-strength-slider" type="range" min="0" max="100" step="1" value="${value}" oninput="this.closest('.upscale-shot-controls').querySelector('output').value=this.value" onchange="saveShotUpscaleStrength(${jsArg(manifest)},${row.index},this.value)">
              <div class="upscale-shot-actions">
                <small>${inherited ? `Using the ${defaultStrength}% default` : 'Custom strength for this shot'}</small>
                <button type="button" title="Use the default strength" onclick="saveShotUpscaleStrength(${jsArg(manifest)},${row.index},'')" ${inherited ? 'disabled' : ''}>Use Default</button>
              </div>
              ${upscaleShotCqLumaHtml(s, row, manifest)}
            </div>
          </article>
        `;
      }).join('')}
      </div>
    </section>
  `;
}

function upscaleShotCqLumaHtml(s, row, manifest) {
  if (s.method !== 'ltx25cq') return '';
  const projectDefault = s.cq_colour === 'source';
  const own = String(row.cq_luma_only || '').trim().toLowerCase();
  const checked = own === 'true' || own === 'false' ? own === 'true' : projectDefault;
  const skip = String(row.cq_skip || '').trim().toLowerCase() === 'true';
  return `
    <div class="upscale-shot-actions">
      <label class="checkbox-field" title="Leave this shot out of the CQ Enhancer: the finishing upscaler works on its source frames instead. Use it where CQ redraws something it should not, such as faces or eyes.">
        <input type="checkbox" ${skip ? 'checked' : ''} onchange="saveShotCqSkip(${jsArg(manifest)},${row.index},this.checked)">
        Skip CQ for this shot
      </label>
    </div>
    <div class="upscale-shot-actions">
      <label class="checkbox-field" title="Take only brightness detail from the CQ Enhancer and keep this shot's source colour. Applied when the upscale is delivered, so changing it does not re-render.">
        <input type="checkbox" ${checked ? 'checked' : ''} onchange="saveShotCqLumaOnly(${jsArg(manifest)},${row.index},this.checked)">
        CQ luma only (keep source colour)
      </label>
      <small>${own ? 'Custom for this shot' : 'Project CQ colour setting'}</small>
    </div>
    ${upscaleShotCqGuidesHtml(row, manifest)}
    ${upscaleShotCqAnchorHtml(s, row, manifest)}
  `;
}

function upscaleShotCqAnchorHtml(s, row, manifest) {
  // Mirrors cq_chunk_plan: a shot longer than the CQ chunk limit splits into equal pieces.
  const fps = Number(row.fps) || 24;
  const length = Math.max(1, Number(row.end_boundary_frame) - Number(row.start_frame));
  const limit = Math.max(1, Math.round(Number(s.cq_chunk_seconds || 15) * fps));
  const pieces = Math.ceil(length / limit);
  if (pieces < 2) return '';
  // Blank (or 1) is Automatic: the look carries on from the start of the shot, as every
  // unsplit shot's does.
  const chosen = Math.min(pieces, Math.max(1, Number(row.cq_anchor_chunk) || 1));
  const automatic = chosen === 1;
  const parts = Array.from({ length: pieces }, (_, piece) => {
    const from = Math.floor(length * piece / pieces) / fps;
    const to = Math.floor(length * (piece + 1) / pieces) / fps;
    const middle = Number(row.start) + (from + to) / 2;
    const selected = !automatic && piece + 1 === chosen;
    const label = `${from.toFixed(1)}–${to.toFixed(1)} s`;
    return `
      <button type="button" class="cq-look-part ${selected ? 'is-selected' : ''}" data-label="${label}"
        onclick="openCqLookViewer(${row.index},${piece + 1})" title="Enlarge to compare and choose">
        <img data-cq-look-thumb data-index="${row.index}" data-time="${middle.toFixed(3)}" alt="">
        <span>${label}</span>
      </button>`;
  }).join('');
  return `
    <div class="cq-look" data-shot-index="${row.index}" data-manifest="${esc(manifest)}" data-chosen="${automatic ? '' : chosen}">
      <div class="cq-look-head">
        <strong title="CQ renders at most ${Number(s.cq_chunk_seconds || 15)} s at a time, so this shot is made in ${pieces} parts, each starting from the one beside it so they match. Automatic carries the look on from the start of the shot, like every other shot. Choose a part (shown from the latest upscale) to make the whole shot follow its colours, clothes and faces instead; the other parts are then re-rendered from it.">Shot look</strong>
        <button type="button" class="cq-look-auto ${automatic ? 'is-selected' : ''}" onclick="saveShotCqAnchor(${jsArg(manifest)},${row.index},'')">Automatic</button>
      </div>
      <div class="cq-look-parts">${parts}</div>
      <small>${automatic
        ? `CQ makes this shot in ${pieces} parts; the look carries on from the start, as in other shots. Click a part to enlarge, compare and choose.`
        : `The whole shot follows the look of part ${chosen}. Automatic goes back to the usual behaviour.`}</small>
    </div>
  `;
}

// The enlarged view of a shot's parts: one at a time (arrow keys step between them, which shows
// colour changes best) or all side by side, with "Use this look" on each.
let cqLookView = null;

function openCqLookViewer(index, focus) {
  const look = document.querySelector(`.cq-look[data-shot-index="${index}"]`);
  if (!look) return;
  const parts = [...look.querySelectorAll('.cq-look-part')].map((button, piece) => ({
    number: piece + 1,
    label: button.dataset.label,
    src: button.querySelector('img').getAttribute('src') || '',
  }));
  cqLookView = {
    index,
    manifest: look.dataset.manifest,
    chosen: Number(look.dataset.chosen) || 0,
    parts,
    focus: focus || 0,
  };
  drawCqLookViewer();
}

function drawCqLookViewer() {
  const view = cqLookView;
  if (!view) return;
  let modal = document.getElementById('cqLookModal');
  if (!modal) {
    modal = document.createElement('div');
    modal.id = 'cqLookModal';
    modal.className = 'image-modal';
    document.body.appendChild(modal);
    document.addEventListener('keydown', cqLookViewerKeys);
  }
  modal.classList.remove('hidden');
  const shown = view.focus ? view.parts.filter(part => part.number === view.focus) : view.parts;
  const figure = part => {
    const using = view.chosen === part.number;
    return `
      <figure class="cq-look-big ${using ? 'is-selected' : ''}">
        ${part.src
          ? `<img src="${part.src}" alt="Part ${part.number}" ${view.focus ? '' : `onclick="stepCqLookViewer(0, ${part.number})" title="Enlarge this part"`}>`
          : '<div class="cq-look-missing">Not upscaled yet</div>'}
        <figcaption>
          <span>Part ${part.number} of ${view.parts.length} · ${part.label}</span>
          <button type="button" class="${using ? '' : 'primary'}" ${using ? 'disabled' : ''} onclick="chooseCqLook(${part.number})">${using ? 'Using this look' : 'Use this look'}</button>
        </figcaption>
      </figure>`;
  };
  modal.innerHTML = `
    <div class="image-modal-backdrop" onclick="closeCqLookViewer()"></div>
    <div class="image-modal-panel cq-look-panel">
      <div class="image-modal-heading">
        <strong>Shot ${view.index + 1} look${view.focus ? ` · part ${view.focus}` : ' · all parts'}</strong>
        <div class="actions">
          ${view.focus ? `
            <button type="button" onclick="stepCqLookViewer(-1)" ${view.focus === 1 ? 'disabled' : ''} aria-label="Previous part">◀</button>
            <button type="button" onclick="stepCqLookViewer(1)" ${view.focus === view.parts.length ? 'disabled' : ''} aria-label="Next part">▶</button>
            <button type="button" onclick="stepCqLookViewer(0, 0)">Side by side</button>`
          : `<button type="button" onclick="stepCqLookViewer(0, 1)">One at a time</button>`}
          <button type="button" class="${view.chosen ? '' : 'is-selected'}" onclick="chooseCqLook(0)" title="The look carries on from the start of the shot, as in other shots">Automatic</button>
          <button type="button" onclick="closeCqLookViewer()">Close</button>
        </div>
      </div>
      <div class="cq-look-grid" style="--cq-look-columns:${shown.length}">${shown.map(figure).join('')}</div>
      <small class="cq-look-hint">Frames are from the latest upscale, at the middle of each part. ${view.focus ? 'Use ◀ ▶ or the arrow keys to flick between parts.' : 'Click a frame to enlarge it.'}</small>
    </div>
  `;
}

function stepCqLookViewer(delta, focus = null) {
  if (!cqLookView) return;
  const count = cqLookView.parts.length;
  cqLookView.focus = focus !== null ? focus : Math.min(count, Math.max(1, cqLookView.focus + delta));
  drawCqLookViewer();
}

function cqLookViewerKeys(event) {
  const modal = document.getElementById('cqLookModal');
  if (!cqLookView || !modal || modal.classList.contains('hidden')) return;
  if (event.key === 'Escape') closeCqLookViewer();
  else if (event.key === 'ArrowLeft' && cqLookView.focus) stepCqLookViewer(-1);
  else if (event.key === 'ArrowRight' && cqLookView.focus) stepCqLookViewer(1);
  else return;
  event.preventDefault();
}

async function chooseCqLook(number) {
  const view = cqLookView;
  if (!view) return;
  closeCqLookViewer();
  // Part 1 is what Automatic already does, so it is stored as Automatic.
  await saveShotCqAnchor(view.manifest, view.index, number > 1 ? String(number) : '');
}

function closeCqLookViewer() {
  const modal = document.getElementById('cqLookModal');
  if (modal) modal.classList.add('hidden');
  cqLookView = null;
}

function bindCqLookThumbs() {
  // Each part's thumbnail is the latest upscale at that part's middle frame.
  document.querySelectorAll('img[data-cq-look-thumb]').forEach(async image => {
    const query = new URLSearchParams({ index: image.dataset.index, time: image.dataset.time });
    try {
      const result = await api('/api/upscale-shot-comparison?' + query.toString());
      if (result.ok && (result.after || result.before)) image.src = media(result.after || result.before);
    } catch (err) {
      // A missing thumbnail leaves the part's time label to identify it.
    }
  });
}

function upscaleShotCqGuidesHtml(row, manifest) {
  const numbers = row.cq_guide_shot_numbers || [];
  const id = `shotCqGuides_${row.index}`;
  return `
    <div class="upscale-shot-guides">
      <label for="${id}" title="CQ renders this shot straight after a moment of each guide shot's finished render, so it carries on their colours, clothes and faces. Use shots from the same scene, ideally the same camera set-up (e.g. the other A shots of an A/B conversation). Guide shots are rendered first; changing a guide re-renders the shots it guides.">Guide shots</label>
      <input id="${id}" type="text" inputmode="numeric" placeholder="e.g. 3, 7" value="${esc(numbers.join(', '))}" onchange="saveShotCqGuides(${jsArg(manifest)},${row.index},this.value)">
      <small>${numbers.length ? `Follows the look of shot${numbers.length > 1 ? 's' : ''} ${numbers.join(', ')}` : 'None: CQ chooses this shot’s colours on its own'}</small>
    </div>
  `;
}

function bindUpscaleShotComparisons() {
  const cards = [...document.querySelectorAll('[data-upscale-shot-comparison]')];
  cards.forEach(card => {
    const player = card.querySelector('.comparison-player');
    const slider = card.querySelector('.compare-slider');
    const after = player && player.querySelector('.compare-after');
    const mask = player && player.querySelector('.compare-after-mask');
    const handle = player && player.querySelector('.compare-handle');
    const status = player && player.querySelector('.upscale-comparison-status');
    if (!player || !slider || !after || !mask || !handle || !status) return;

    const setSplit = () => {
      after.style.clipPath = `inset(0 ${100 - Number(slider.value)}% 0 0)`;
      mask.style.width = slider.value + '%';
      handle.style.left = slider.value + '%';
    };
    slider.addEventListener('input', setSplit);
    setSplit();
  });

  if (!('IntersectionObserver' in window)) {
    cards.forEach(loadUpscaleShotComparison);
    return;
  }
  const observer = new IntersectionObserver(entries => {
    entries.filter(entry => entry.isIntersecting).forEach(entry => {
      observer.unobserve(entry.target);
      loadUpscaleShotComparison(entry.target);
    });
  }, { rootMargin: '500px 0px' });
  cards.forEach(card => observer.observe(card));
}

async function loadUpscaleShotComparison(card) {
  const player = card.querySelector('.comparison-player');
  const slider = card.querySelector('.compare-slider');
  const after = player && player.querySelector('.compare-after');
  const status = player && player.querySelector('.upscale-comparison-status');
  if (!player || !slider || !after || !status) return;
  const query = new URLSearchParams({ index: card.dataset.index, time: card.dataset.time });
  try {
    const result = await api('/api/upscale-shot-comparison?' + query.toString());
    if (!result.ok) throw new Error(result.error || 'Comparison unavailable');
    const before = player.querySelector('.compare-before');
    if (result.before) {
      if (before && before.tagName === 'IMG') before.src = media(result.before);
      else if (before) before.outerHTML = `<img class="compare-before" src="${media(result.before)}" alt="Shot ${Number(card.dataset.index) + 1} input">`;
    }
    if (result.after) {
      after.addEventListener('load', () => {
        after.classList.remove('hidden');
        player.classList.add('has-render');
        slider.disabled = false;
        status.textContent = result.stale === 'true' ? 'Settings changed — run Upscaling to refresh this comparison' : '';
        status.classList.toggle('is-warning', result.stale === 'true');
        status.classList.toggle('hidden', !status.textContent);
      }, { once: true });
      after.src = media(result.after);
    } else {
      slider.disabled = true;
      status.textContent = 'Run Upscaling to add the rendered side';
      status.classList.add('is-muted');
    }
  } catch (error) {
    slider.disabled = true;
    status.textContent = error.message || 'Comparison unavailable';
    status.classList.add('is-warning');
  }
}

function bindCleanupComparison() {
  bindVideoComparison('cleanupCompareSlider');
}

function bindVideoComparison(sliderId) {
  const slider = document.getElementById(sliderId);
  // The slider follows its player; a page can hold several comparisons (CQ, then its finisher).
  const player = slider && slider.previousElementSibling;
  if (!player || !player.classList.contains('comparison-player')) return;
  const before = player.querySelector('.compare-before');
  const after = player.querySelector('.compare-after');
  const mask = player.querySelector('.compare-after-mask');
  const handle = player.querySelector('.compare-handle');
  if (!before || !after || !mask || !handle) return;

  const setSplit = () => {
    after.style.clipPath = `inset(0 ${100 - Number(slider.value)}% 0 0)`;
    mask.style.width = slider.value + '%';
    handle.style.left = slider.value + '%';
  };
  const sync = force => {
    if (!after.readyState) return;
    const tolerance = force ? 0.02 : 0.18;
    if (Math.abs((after.currentTime || 0) - (before.currentTime || 0)) > tolerance) {
      try { after.currentTime = before.currentTime || 0; } catch {}
    }
  };

  slider.addEventListener('input', setSplit);
  before.addEventListener('play', () => { sync(true); after.play().catch(() => {}); });
  before.addEventListener('pause', () => after.pause());
  before.addEventListener('seeking', () => sync(true));
  before.addEventListener('timeupdate', () => sync(false));
  before.addEventListener('ratechange', () => { after.playbackRate = before.playbackRate; });
  setSplit();
}

function liveCompositeHtml(s) {
  if (!s.outpainted_video && !s.source && !s.colorized_video) {
    return '<p class="shot-empty">Run the earlier phases to preview the live composite.</p>';
  }

  const layout = recompLayout();
  const shape = layout ? ` style="aspect-ratio:${layout.canvas[0]}/${layout.canvas[1]}"` : '';
  return `
    <div class="live-composite"${shape}>
      ${s.outpainted_video ? `<video id="recompVideo" class="sync-layer-video live-outpaint" src="${media(s.outpainted_video)}" controls preload="metadata"></video>` : ''}
      ${originalLiveLayerHtml(s, !s.outpainted_video)}
      ${s.colorized_video ? `<video class="sync-layer-video color-preview-source" src="${media(s.colorized_video)}" muted preload="metadata" style="visibility:hidden;pointer-events:none"></video><canvas class="live-color live-color-accurate"></canvas>` : ''}
    </div>
  `;
}

function originalLiveLayerHtml(s, asBase = false) {
  if (!s.source) return '';
  if (asBase) return `<video id="recompVideo" class="sync-layer-video live-outpaint live-original" src="${media(s.source)}" controls preload="metadata" style="object-fit:contain"></video>`;
  // The window is the part of the canvas the source covers; the video inside it is the whole
  // source, sized and shifted so that only its trimmed part shows through the window.
  const fill = `${sourceInWindowStyle()};object-fit:fill`;
  const picture = sourceBlackTransparent()
    ? `<video class="sync-layer-video source-mask-video" src="${media(s.source)}" muted preload="metadata"></video><canvas class="source-mask-canvas" style="${fill}"></canvas>`
    : `<video class="sync-layer-video live-source" src="${media(s.source)}" muted preload="metadata" style="${fill}"></video>`;
  return `<div class="live-original source-window" style="${sourceWindowStyle(s)}">${picture}</div>`;
}

function layerPreviewHtml(s) {
  return `
    <div class="layer-preview-grid">
      <div><label>Outpainted</label>${s.outpainted_video ? layerVideo(s.outpainted_video, 'layer-outpaint') : missingImage('N/A for colourisation-only')}</div>
      <div><label>Original, feathered</label>${originalLayerPreviewHtml(s)}</div>
      <div><label>Color</label>${layerVideo(s.colorized_video, 'layer-colour', colorLayerStyle(s))}</div>
    </div>
  `;
}

function originalLayerPreviewHtml(s) {
  if (!s.source) return missingImage('Video not present');
  if (!s.outpainted_video) return layerVideo(s.source, 'layer-original');
  if (!sourceBlackTransparent()) {
    return layerVideo(s.source, 'layer-original', originalFeatherStyle(s));
  }
  return `<canvas class="layer-original source-mask-canvas" style="${originalFeatherStyle(s)}"></canvas>`;
}

function layerVideo(path, cls, style = '') {
  if (!path) return missingImage('Video not present');
  return `<video class="sync-layer-video ${cls}" src="${media(path)}" muted preload="metadata" style="${style}"></video>`;
}

function sourceBlackTransparent() {
  return settings('outpaint').outpaint_all_black_regions === 'true';
}

function colorLayerStyle(s) {
  const rawSaturation = Math.max(0, Number(s.saturation || 100));
  const saturation = rawSaturation > 4 ? rawSaturation / 100 : rawSaturation;
  const temp = Number(s.temperature || 6500);
  const rawOpacity = Math.max(0, Number(s.color_opacity || 100));
  const opacity = Math.max(0, Math.min(1, rawOpacity > 1 ? rawOpacity / 100 : rawOpacity));
  const hue = Math.max(-18, Math.min(18, (6500 - temp) / 180));
  return `filter:saturate(${saturation});opacity:${opacity};hue-rotate(${hue}deg)`;
}

// Where Recomposition puts the source (trims, extends, each outpaint chunk's offset), in
// delivery-canvas pixels; null until the server has both the source and the outpainted video.
function recompLayout() {
  const layout = state.recomp_layout;
  return layout && layout.canvas && layout.placement ? layout : null;
}

function sourceShiftAt(seconds) {
  const offsets = (recompLayout() || {}).offsets || [];
  const span = offsets.find(item => item.end_seconds == null || seconds < Number(item.end_seconds));
  return span ? { x: Number(span.x) || 0, y: Number(span.y) || 0 } : { x: 0, y: 0 };
}

// The edges that meet generated canvas, as final_composite.py decides them: an axis is
// feathered when the source, at any chunk's offset, stops short of the canvas on that axis.
function sourceFeatherEdges() {
  const layout = recompLayout();
  if (!layout) {
    const tall = sourceAspectRatio() > targetAspectRatio();
    return { horizontal: !tall, vertical: tall };
  }
  const [width, height] = layout.canvas;
  const [x, y, w, h] = layout.placement;
  const moves = layout.offsets && layout.offsets.length ? layout.offsets : [{ x: 0, y: 0 }];
  return {
    horizontal: moves.some(move => x + move.x > 0 || x + move.x + w < width),
    vertical: moves.some(move => y + move.y > 0 || y + move.y + h < height),
  };
}

function originalFeatherStyle(s) {
  const feather = Math.max(1, Number(s.feather_pixels || 80));
  const layout = recompLayout();
  // --feather-pixels is measured on the canvas; the gradient runs across the source's box.
  const percent = size => Math.max(0.5, Math.min(50, layout ? feather / Math.max(1, size) * 100 : feather / 8));
  const edges = sourceFeatherEdges();
  const gradients = [];
  if (edges.horizontal) {
    const edge = percent(layout && layout.placement[2]);
    gradients.push(`linear-gradient(90deg,transparent 0,#000 ${edge}%,#000 ${100 - edge}%,transparent 100%)`);
  }
  if (edges.vertical) {
    const edge = percent(layout && layout.placement[3]);
    gradients.push(`linear-gradient(180deg,transparent 0,#000 ${edge}%,#000 ${100 - edge}%,transparent 100%)`);
  }
  if (!gradients.length) return '';
  const image = gradients.join(',');
  return `-webkit-mask-image:${image};mask-image:${image};-webkit-mask-composite:source-in;mask-composite:intersect`;
}

function sourceWindowStyle(s, seconds = 0) {
  const layout = recompLayout();
  if (!layout) return `overflow:hidden;${originalLayerBoxStyle()};${originalFeatherStyle(s)}`;
  const [width, height] = layout.canvas;
  const [x, y, w, h] = layout.placement;
  const shift = sourceShiftAt(seconds);
  return `overflow:hidden;left:${(x + shift.x) / width * 100}%;top:${(y + shift.y) / height * 100}%;`
    + `width:${w / width * 100}%;height:${h / height * 100}%;right:auto;bottom:auto;${originalFeatherStyle(s)}`;
}

function sourceInWindowStyle() {
  const layout = recompLayout();
  if (!layout) return 'left:0;top:0;width:100%;height:100%';
  const [sourceW, sourceH] = layout.source;
  const [left, top, visibleW, visibleH] = layout.visible;
  return `left:${-left / visibleW * 100}%;top:${-top / visibleH * 100}%;`
    + `width:${sourceW / visibleW * 100}%;height:${sourceH / visibleH * 100}%;right:auto;bottom:auto`;
}

// Follow the outpaint chunks' offsets as the preview plays.
function moveSourceWindow(seconds) {
  const layout = recompLayout();
  if (!layout || !layout.offsets || !layout.offsets.length) return;
  const [width, height] = layout.canvas;
  const shift = sourceShiftAt(seconds);
  document.querySelectorAll('.source-window').forEach(el => {
    el.style.left = `${(layout.placement[0] + shift.x) / width * 100}%`;
    el.style.top = `${(layout.placement[1] + shift.y) / height * 100}%`;
  });
}

function originalLayerBoxStyle() {
  const sourceAspect = sourceAspectRatio();
  const targetAspect = targetAspectRatio();
  if (!sourceAspect || !targetAspect) return '';

  if (sourceAspect <= targetAspect) {
    const width = Math.max(1, Math.min(100, (sourceAspect / targetAspect) * 100));
    const left = (100 - width) / 2;
    return `width:${width}%;height:100%;left:${left}%;right:auto;top:0;bottom:auto`;
  }

  const height = Math.max(1, Math.min(100, (targetAspect / sourceAspect) * 100));
  const top = (100 - height) / 2;
  return `width:100%;height:${height}%;top:${top}%;bottom:auto;left:0;right:auto`;
}

function sourceAspectRatio() {
  const text = (state.source_info && state.source_info.aspect) || '';
  const value = Number(String(text).split(':')[0]);
  return Number.isFinite(value) && value > 0 ? value : 4 / 3;
}

function targetAspectRatio() {
  const value = settings('outpaint').target_aspect || '16:9';
  const parts = String(value).split(':').map(Number);
  if (parts.length === 2 && parts[0] > 0 && parts[1] > 0) return parts[0] / parts[1];
  const numeric = Number(value);
  return Number.isFinite(numeric) && numeric > 0 ? numeric : 16 / 9;
}

function wireEditorVideo() {
  const mainVideo = document.getElementById('recompVideo');
  const scrubber = document.getElementById('recompScrub');
  const layers = [...document.querySelectorAll('.sync-layer-video')].filter(item => item !== mainVideo);

  setupSourceBlackPreview();
  setupAccurateColorPreview();
  if (!mainVideo || !scrubber) return;

  const syncLayers = force => {
    const tolerance = force ? 0.02 : 0.18;
    for (const item of layers) {
      if (!item.readyState) continue;
      if (Math.abs((item.currentTime || 0) - (mainVideo.currentTime || 0)) <= tolerance) continue;
      try {
        item.currentTime = mainVideo.currentTime || 0;
      } catch {}
    }
  };

  mainVideo.addEventListener('loadedmetadata', () => {
    scrubber.value = 0;
    syncLayers(true);
    moveSourceWindow(mainVideo.currentTime || 0);
  });
  mainVideo.addEventListener('play', () => {
    syncLayers(true);
    layers.forEach(item => item.play().catch(() => {}));
  });
  mainVideo.addEventListener('pause', () => layers.forEach(item => item.pause()));
  mainVideo.addEventListener('seeking', () => {
    syncLayers(true);
    moveSourceWindow(mainVideo.currentTime || 0);
  });
  mainVideo.addEventListener('timeupdate', () => {
    moveSourceWindow(mainVideo.currentTime || 0);
    if (mainVideo.duration && !scrubber.matches(':active')) {
      scrubber.value = Math.round((mainVideo.currentTime / mainVideo.duration) * 1000);
    }
    syncLayers(false);
  });
  mainVideo.addEventListener('ratechange', () => {
    layers.forEach(item => {
      item.playbackRate = mainVideo.playbackRate;
    });
  });
  updateRecompPreview();
}

function setupAccurateColorPreview() {
  if (recompColorFrame) {
    cancelAnimationFrame(recompColorFrame);
    recompColorFrame = 0;
  }
  const canvas = document.querySelector('.live-color-accurate');
  const color = document.querySelector('.color-preview-source');
  const main = document.getElementById('recompVideo');
  if (!canvas || !color || !main) return;

  const scratch = document.createElement('canvas');
  const scratchCtx = scratch.getContext('2d', { willReadFrequently: true });
  const draw = () => {
    const activeCanvas = document.querySelector('.live-color-accurate');
    const activeColor = document.querySelector('.color-preview-source');
    const activeMain = document.getElementById('recompVideo');
    if (!activeCanvas || !activeColor || !activeMain) {
      recompColorFrame = 0;
      return;
    }
    drawAccurateColorComposite(activeCanvas, activeMain, activeColor, scratch, scratchCtx);
    recompColorFrame = requestAnimationFrame(draw);
  };

  draw();
}

function drawAccurateColorComposite(canvas, mainVideo, colorVideo, scratch, scratchCtx) {
  if (!mainVideo.videoWidth || !mainVideo.videoHeight || mainVideo.readyState < 2 || colorVideo.readyState < 2) return;
  const scale = Math.min(1, 960 / mainVideo.videoWidth);
  const width = Math.max(2, Math.round(mainVideo.videoWidth * scale));
  const height = Math.max(2, Math.round(mainVideo.videoHeight * scale));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  if (scratch.width !== width || scratch.height !== height) {
    scratch.width = width;
    scratch.height = height;
  }

  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.clearRect(0, 0, width, height);
  if (document.getElementById('showLayerOutpaint')?.checked ?? true) {
    ctx.drawImage(mainVideo, 0, 0, width, height);
  } else {
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, width, height);
  }

  const sourceVideo = document.querySelector('.source-mask-video') || document.querySelector('video.live-source');
  const showOriginal = document.getElementById('showLayerOriginal')?.checked ?? true;
  if (sourceVideo && showOriginal && sourceVideo.readyState >= 2) {
    drawSourceLayerToContext(ctx, sourceVideo, width, height, mainVideo.currentTime || 0);
  }

  const base = ctx.getImageData(0, 0, width, height);
  scratchCtx.clearRect(0, 0, width, height);
  scratchCtx.drawImage(colorVideo, 0, 0, width, height);
  const color = scratchCtx.getImageData(0, 0, width, height);
  applyColorComposite(base.data, color.data, settings('recomp'), referenceLuminanceCurveAt(mainVideo.currentTime || 0), width, height);
  ctx.putImageData(base, 0, 0);
}

function drawSourceLayerToContext(ctx, sourceVideo, width, height, seconds = 0) {
  const layout = recompLayout();
  let crop = [0, 0, sourceVideo.videoWidth, sourceVideo.videoHeight];
  let x, y, drawW, drawH;
  let scale = 1;
  if (layout) {
    // Same placement as the live layers: the trimmed source, at this moment's chunk offset.
    scale = width / layout.canvas[0];
    const videoScale = sourceVideo.videoWidth / Math.max(1, layout.source[0]);
    crop = layout.visible.map(value => value * videoScale);
    const shift = sourceShiftAt(seconds);
    x = Math.round((layout.placement[0] + shift.x) * scale);
    y = Math.round((layout.placement[1] + shift.y) * scale);
    drawW = Math.max(2, Math.round(layout.placement[2] * scale));
    drawH = Math.max(2, Math.round(layout.placement[3] * scale));
  } else {
    const sourceAspect = sourceVideo.videoWidth / Math.max(1, sourceVideo.videoHeight);
    drawH = height;
    drawW = Math.max(2, Math.round(drawH * sourceAspect));
    x = Math.round((width - drawW) / 2);
    y = 0;
  }
  const temp = document.createElement('canvas');
  temp.width = width;
  temp.height = height;
  const tctx = temp.getContext('2d', { willReadFrequently: true });
  tctx.drawImage(sourceVideo, crop[0], crop[1], crop[2], crop[3], x, y, drawW, drawH);
  const image = tctx.getImageData(0, 0, width, height);
  const data = image.data;
  const feather = Math.max(1, Number(settings('recomp').feather_pixels || 80) * scale);
  const edges = sourceFeatherEdges();
  const threshold = sourceBlackTransparent() ? 24 : -1;
  for (let i = 0; i < data.length; i += 4) {
    const pixel = i / 4;
    const px = pixel % width;
    const py = Math.floor(pixel / width);
    let alpha = 255;
    if (edges.horizontal) alpha = Math.min(alpha, 255 * Math.min(px - x, x + drawW - px) / feather);
    if (edges.vertical) alpha = Math.min(alpha, 255 * Math.min(py - y, y + drawH - py) / feather);
    alpha = Math.max(0, alpha);
    if (threshold >= 0 && Math.max(data[i], data[i + 1], data[i + 2]) <= threshold) alpha = 0;
    data[i + 3] = Math.min(data[i + 3], alpha);
  }
  tctx.putImageData(image, 0, 0);
  ctx.drawImage(temp, 0, 0);
}

function referenceLuminanceCurveAt(seconds) {
  if (settings('recomp').reference_luminance_match !== 'true') return null;
  const plan = (state.reference_luminance && state.reference_luminance.plan) || [];
  const item = plan.find(span => seconds >= Number(span.start_seconds || 0)
    && (span.end_seconds == null || seconds < Number(span.end_seconds)));
  return item && item.curve ? item.curve : null;
}

function remapReferenceLuminance(value, curve) {
  if (!curve || curve.length < 2) return value;
  const normalized = Math.max(0, Math.min(1, value / 255));
  for (let i = 1; i < curve.length; i += 1) {
    const left = curve[i - 1];
    const right = curve[i];
    if (normalized > Number(right[0]) && i < curve.length - 1) continue;
    const width = Math.max(0.000001, Number(right[0]) - Number(left[0]));
    const amount = Math.max(0, Math.min(1, (normalized - Number(left[0])) / width));
    return 255 * (Number(left[1]) + (Number(right[1]) - Number(left[1])) * amount);
  }
  return value;
}

function applyColorComposite(base, color, s, luminanceCurve = null, width = 0, height = 0) {
  const saturation = normalizedPercent(s.saturation || 100, 1);
  const opacity = Math.max(0, Math.min(1, normalizedPercent(s.color_opacity || 100, 1)));
  const [redBalance, blueBalance] = kelvinBalance(s.temperature || 6500);
  const pixels = base.length / 4;
  const baseY = new Float32Array(pixels);
  const colorY = new Float32Array(pixels);
  // First pass: grade the colour layer in place and note both layers' brightness.
  for (let i = 0, p = 0; i < base.length; i += 4, p += 1) {
    const br = base[i];
    const bg = base[i + 1];
    const bb = base[i + 2];
    let cr = color[i];
    let cg = color[i + 1];
    let cb = color[i + 2];
    [cr, cg, cb] = adjustSaturationRgb(cr, cg, cb, saturation);
    const shadow = 1 - Math.max(cr, cg, cb) / 255;
    cr = clampByte(cr + redBalance * shadow * 255);
    cb = clampByte(cb + blueBalance * shadow * 255);
    color[i] = br * (1 - opacity) + cr * opacity;
    color[i + 1] = bg * (1 - opacity) + cg * opacity;
    color[i + 2] = bb * (1 - opacity) + cb * opacity;
    baseY[p] = remapReferenceLuminance(0.299 * br + 0.587 * bg + 0.114 * bb, luminanceCurve);
    colorY[p] = 0.299 * color[i] + 0.587 * color[i + 1] + 0.114 * color[i + 2];
  }
  // Mirrors final_composite.append_color_luminance: Y += share * (blur(colour) - blur(base)).
  const share = colorLuminanceShare(s);
  if (share > 0 && width * height === pixels) {
    const radius = Math.max(1, Math.round(Math.max(1, height / 360)));
    const baseBlur = boxBlurPlane(baseY, width, height, radius);
    const colorBlur = boxBlurPlane(colorY, width, height, radius);
    for (let p = 0; p < pixels; p += 1) baseY[p] += share * (colorBlur[p] - baseBlur[p]);
  }
  for (let i = 0, p = 0; i < base.length; i += 4, p += 1) {
    const cr = color[i];
    const cg = color[i + 1];
    const cb = color[i + 2];
    const y = Math.max(0, Math.min(255, baseY[p]));
    const u = -0.168736 * cr - 0.331264 * cg + 0.5 * cb + 128;
    const v = 0.5 * cr - 0.418688 * cg - 0.081312 * cb + 128;
    base[i] = clampByte(y + 1.402 * (v - 128));
    base[i + 1] = clampByte(y - 0.344136 * (u - 128) - 0.714136 * (v - 128));
    base[i + 2] = clampByte(y + 1.772 * (u - 128));
    base[i + 3] = 255;
  }
}

function colorLuminanceShare(s) {
  const number = Number(s.color_luminance || 0);
  return Number.isFinite(number) ? Math.max(0, Math.min(1, number / 100)) : 0;
}

// Separable box blur, close enough to the export's Gaussian at these radii.
function boxBlurPlane(plane, width, height, radius) {
  const across = new Float32Array(plane.length);
  const out = new Float32Array(plane.length);
  const span = radius * 2 + 1;
  for (let y = 0; y < height; y += 1) {
    const row = y * width;
    let sum = 0;
    for (let x = -radius; x <= radius; x += 1) sum += plane[row + Math.max(0, Math.min(width - 1, x))];
    for (let x = 0; x < width; x += 1) {
      across[row + x] = sum / span;
      sum += plane[row + Math.min(width - 1, x + radius + 1)] - plane[row + Math.max(0, x - radius)];
    }
  }
  for (let x = 0; x < width; x += 1) {
    let sum = 0;
    for (let y = -radius; y <= radius; y += 1) sum += across[Math.max(0, Math.min(height - 1, y)) * width + x];
    for (let y = 0; y < height; y += 1) {
      out[y * width + x] = sum / span;
      sum += across[Math.min(height - 1, y + radius + 1) * width + x] - across[Math.max(0, y - radius) * width + x];
    }
  }
  return out;
}

function normalizedPercent(value, fallback) {
  const number = Number(value);
  if (!Number.isFinite(number)) return fallback;
  return number > 4 ? number / 100 : number;
}

function kelvinBalance(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return [0, 0];
  if (Math.abs(number) <= 20) return [Math.max(number, 0), Math.max(-number, 0)];
  const delta = Math.max(-4000, Math.min(4000, number - 6500));
  const strength = Math.abs(delta) / 4000 * 0.12;
  return delta < 0 ? [strength, 0] : [0, strength];
}

function adjustSaturationRgb(r, g, b, saturation) {
  const y = 0.299 * r + 0.587 * g + 0.114 * b;
  return [
    clampByte(y + (r - y) * saturation),
    clampByte(y + (g - y) * saturation),
    clampByte(y + (b - y) * saturation),
  ];
}

function clampByte(value) {
  return Math.max(0, Math.min(255, Math.round(value)));
}

function setupSourceBlackPreview() {
  if (recompMaskFrame) {
    cancelAnimationFrame(recompMaskFrame);
    recompMaskFrame = 0;
  }
  if (!sourceBlackTransparent()) return;

  const source = document.querySelector('.source-mask-video');
  const canvases = [...document.querySelectorAll('.source-mask-canvas')];
  if (!source || !canvases.length) return;

  const draw = () => {
    const activeSource = document.querySelector('.source-mask-video');
    const activeCanvases = [...document.querySelectorAll('.source-mask-canvas')];
    if (!activeSource || !activeCanvases.length) {
      recompMaskFrame = 0;
      return;
    }
    drawSourceBlackMask(activeSource, activeCanvases);
    recompMaskFrame = requestAnimationFrame(draw);
  };

  source.addEventListener('loadeddata', () => drawSourceBlackMask(source, canvases), { once: true });
  draw();
}

function drawSourceBlackMask(source, canvases) {
  if (!source.videoWidth || !source.videoHeight || source.readyState < 2) return;
  const threshold = 24;
  const shrink = 2;
  const scale = Math.min(1, 960 / source.videoWidth);
  const width = Math.max(2, Math.round(source.videoWidth * scale));
  const height = Math.max(2, Math.round(source.videoHeight * scale));
  for (const canvas of canvases) {
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
    const image = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const data = image.data;
    const blackAt = (x, y) => {
      const clampedX = Math.max(0, Math.min(canvas.width - 1, x));
      const clampedY = Math.max(0, Math.min(canvas.height - 1, y));
      const index = (clampedY * canvas.width + clampedX) * 4;
      return Math.max(data[index], data[index + 1], data[index + 2]) <= threshold;
    };
    for (let i = 0; i < data.length; i += 4) {
      const pixel = i / 4;
      const x = pixel % canvas.width;
      const y = Math.floor(pixel / canvas.width);
      if (
        blackAt(x, y) ||
        blackAt(x - shrink, y) ||
        blackAt(x + shrink, y) ||
        blackAt(x, y - shrink) ||
        blackAt(x, y + shrink) ||
        blackAt(x - shrink, y - shrink) ||
        blackAt(x + shrink, y - shrink) ||
        blackAt(x - shrink, y + shrink) ||
        blackAt(x + shrink, y + shrink)
      ) {
        data[i + 3] = 0;
      }
    }
    ctx.putImageData(image, 0, 0);
  }
}

function scrubEditorVideo(value) {
  const mainVideo = document.getElementById('recompVideo');
  if (!mainVideo || !mainVideo.duration) return;

  mainVideo.currentTime = ((Number(value) || 0) / 1000) * mainVideo.duration;
  document.querySelectorAll('.sync-layer-video').forEach(item => {
    try {
      item.currentTime = mainVideo.currentTime;
    } catch {}
  });
}

function updateRecompPreview() {
  const showOutpaint = document.getElementById('showLayerOutpaint')?.checked ?? true;
  const showOriginal = document.getElementById('showLayerOriginal')?.checked ?? true;
  const showColor = document.getElementById('showLayerColor')?.checked ?? true;
  document.querySelectorAll('.live-outpaint,.layer-outpaint').forEach(el => { el.style.visibility = showOutpaint ? 'visible' : 'hidden'; });
  document.querySelectorAll('.live-original,.layer-original').forEach(el => { el.style.visibility = showOriginal ? 'visible' : 'hidden'; });
  document.querySelectorAll('.live-color,.layer-colour').forEach(el => { el.style.visibility = showColor ? 'visible' : 'hidden'; });
}
