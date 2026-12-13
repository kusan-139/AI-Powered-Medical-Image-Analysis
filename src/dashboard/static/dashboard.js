const $ = id => document.getElementById(id);
const {offline, profiles} = JSON.parse($('selection').textContent);

const tasks = {
  pneumonia: {name: 'Chest X-ray', model: 'EfficientNet-B2', layer: 'Grad-CAM', classes: ['Normal', 'Pneumonia']},
  oct: {name: 'Retinal OCT', model: 'Withheld', layer: 'Grad-CAM', classes: ['CNV', 'DME', 'DRUSEN', 'NORMAL']},
  skin: {name: 'Dermoscopy', model: 'EfficientNet-B1', layer: 'Grad-CAM', classes: ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']},
  brain: {name: 'Brain MRI', model: 'U-Net / ResNet-34', layer: 'Mask'},
};
const numeric = new Intl.NumberFormat('en');
const percent = (value, digits = 2) => Number.isFinite(value) ? (100 * value).toFixed(digits) + '%' : '—';
const decimal = value => Number.isFinite(value) ? value.toFixed(4) : '—';
let task = 'pneumonia';
let imageFile;
let originalUrl;
let outputUrl;
let imageVersion = 0;
let evaluationVersion = 0;
const previousExamples = {};
let loadingMessageTimer;
let trainingHistory;
let octReviewed = false;
let analyzing = false;

async function requestJson(url, options) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || 'Request failed. Please try again.');
  return body;
}

function setNotice(message, error = false) {
  const notice = $('analysis-status');
  notice.textContent = message;
  notice.classList.toggle('error', error);
  notice.hidden = !message;
}

function showLayer(layer) {
  const output = layer === 'output';
  $('original-view').setAttribute('aria-pressed', !output);
  $('output-view').setAttribute('aria-pressed', output);
  const image = $('viewer-image');
  const empty = $('viewer-empty');
  const wantedUrl = output ? outputUrl : originalUrl;
  $('viewer-size').textContent = '';
  image.hidden = true;
  empty.hidden = false;
  const format = task === 'brain' ? 'Segmentation mask' : 'Grad-CAM visualization';
  image.alt = output ? format : tasks[task].name + ' input image';
  if (!wantedUrl) {
    image.removeAttribute('src');
    empty.textContent = imageFile ? 'Preview unavailable for this image format.' : 'Choose an image to begin.';
    return;
  }
  empty.textContent = 'Loading image…';
  image.onload = () => {
    image.hidden = false;
    empty.hidden = true;
    $('viewer-size').textContent = image.naturalWidth + ' × ' + image.naturalHeight + ' px';
  };
  image.onerror = () => {
    empty.textContent = 'Preview unavailable. You can still run analysis.';
  };
  image.src = wantedUrl;
}

function showModel() {
  const spec = profiles[task];
  const p = spec.policy;
  const active = offline && task !== 'oct' ? spec.name : tasks[task].model;
  $('output-context').textContent = (task === 'brain' ? 'Segmentation' : 'Classification') + ' · ' + active;
  $('model-name').textContent = (task === 'oct' ? 'Withheld candidate' : offline ? 'Offline research' : 'Offline selection') + ' · ' + spec.name;
  $('model-params').textContent = [
    spec.input_size.join(' × ') + ' px', numeric.format(spec.parameters) + ' parameters',
    p.temperature ? 'T = ' + decimal(p.temperature) : null
  ].filter(Boolean).join(' · ');
  const rule = {
    pneumonia: 'Pneumonia alert at probability ≥ ' + p.threshold?.toFixed(6) + ' (98% calibration sensitivity target).',
    skin: 'Review ordinary melanoma calls or a four-rotation mean ≥ ' + p.threshold?.toFixed(6) + ' (0°, 90°, 180°, 270°).',
    brain: 'Mask threshold ≥ ' + p.threshold + '.',
    oct: spec.reason + (offline ? ' Use Compare models for offline OCT research.' : '')
  }[task];
  const published = task === 'pneumonia' ? ' This session uses EfficientNet-B2 at 0.50.' :
    task === 'skin' ? ' This session uses ordinary classification.' : '';
  $('model-policy').textContent = rule + (offline ? '' : published);
}

function clearResult() {
  clearComparison();
  outputUrl = undefined;
  setAnalysisPending(false);
  showModel();
  $('output-result').hidden = true;
  $('output-empty').hidden = false;
  $('output-empty').lastElementChild.textContent = task === 'brain'
    ? 'Run analysis to generate a segmentation mask.'
    : task === 'oct' && !octReviewed ? 'OCT predictions require a reviewed checkpoint and its matching calibration report.'
    : 'Run analysis to see the prediction and its Grad-CAM visualization.';
  setNotice('');
  showLayer('original');
}

function setAnalysisPending(pending) {
  analyzing = pending;
  if (offline) $('compare-models').disabled = pending || !imageFile;
  const awaitingReview = task === 'oct' && !octReviewed;
  $('run-analysis').disabled = pending || !imageFile || awaitingReview;
  const output = $('output-view');
  output.disabled = pending || !imageFile || awaitingReview;
  output.textContent = pending ? tasks[task].layer + '…' : tasks[task].layer;
  clearTimeout(loadingMessageTimer);
  $('viewer-loading').hidden = !pending;
  if (!pending) return;

  $('viewer-loading-title').textContent = task === 'brain' ? 'Generating segmentation mask' : 'Generating Grad-CAM';
  const message = $('viewer-loading-message');
  message.textContent = 'The model is processing your image.';
  loadingMessageTimer = setTimeout(() => {
    message.textContent = 'Still working. Thanks for your patience.';
    if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      message.animate([{opacity: 0}, {opacity: 1}], {duration: 280, easing: 'ease-out'});
    }
  }, 3000);
}

function setFile(file, source) {
  imageVersion++;
  if (originalUrl) URL.revokeObjectURL(originalUrl);
  imageFile = file;
  originalUrl = file ? URL.createObjectURL(file) : undefined;
  $('viewer-source').textContent = source;
  $('viewer-filename').textContent = file?.name || '—';
  clearResult();
}

async function loadExample() {
  const selected = task;
  setFile(undefined, 'Dataset example');
  const version = imageVersion;
  $('viewer-empty').textContent = 'Loading example image…';
  try {
    const query = new URLSearchParams({exclude: previousExamples[selected] || ''});
    const response = await fetch('/api/sample/' + selected + '?' + query, {cache: 'no-store'});
    if (!response.ok) throw new Error('No example image is available. You can upload your own file.');
    const blob = await response.blob();
    if (version !== imageVersion) return;
    const name = response.headers.get('Content-Disposition')?.match(/filename="?([^";]+)"?/)?.[1] || (selected + '-example.png');
    previousExamples[selected] = name;
    setFile(new File([blob], name, {type: blob.type}), 'Dataset example');
  } catch (error) {
    if (version !== imageVersion) return;
    $('viewer-empty').textContent = 'Choose an image to begin.';
    setNotice(error.message, true);
  }
}

function clearComparison() {
  if (!offline) return;
  $('comparison').hidden = true;
  $('comparison-cards').replaceChildren();
  $('compare-zoom').close();
  $('zoom-image').removeAttribute('src');
}

function comparisonCard(row) {
  const section = document.createElement('article');
  section.className = 'panel comparison-card';
  const header = document.createElement('header');
  header.className = 'panel-header';
  const names = document.createElement('div');
  const mask = row.task === 'brain';
  const layer = mask ? 'Binary mask' : 'Grad-CAM · ' + row.class;
  const description = row.cam_target === 'Specialist margin' ? layer + ' · pair margin' : layer;
  names.append(cell('h3', row.name), cell('p', description));
  header.append(names);
  const image = new Image();
  image.src = 'data:image/png;base64,' + (mask ? row.mask_b64 : row.gradcam_b64);
  image.alt = row.name + ' · ' + description;
  const visual = document.createElement('button');
  visual.type = 'button';
  visual.className = 'compare-visual';
  visual.append(image, cell('span', 'Enlarge ↗'));
  visual.addEventListener('click', () => {
    $('zoom-title').textContent = image.alt;
    $('zoom-image').src = image.src;
    $('zoom-image').alt = image.alt;
    $('compare-zoom').showModal();
  });
  const details = document.createElement('div');
  details.className = 'compare-readout';
  const decision = (value, yes, no) => cell('p', value ? yes : no, value ? 'decision flag' : 'decision');
  if (mask) {
    details.append(cell('strong', percent(row.foreground_fraction) + ' coverage'),
      cell('p', row.foreground_fraction ? 'Foreground predicted' : 'Empty mask', 'decision'),
      cell('p', 'Mean foreground score · ' + percent(row.mean_foreground_score)));
  } else {
    details.append(cell('strong', row.class + ' · ' + percent(row.confidence)));
    if (row.task === 'pneumonia') {
      details.append(decision(row.pneumonia_alert, 'Pneumonia alert', 'No alert'),
        cell('p', 'Pneumonia score ' + percent(row.probabilities[1], 4) + ' · Alert at ≥ ' + percent(row.policy.threshold, 4)));
    } else if (row.task === 'skin') {
      details.append(decision(row.melanoma_review, 'Refer for review', 'No review flag'),
        cell('p', 'Melanoma mean ' + percent(row.rotation_mean) + ' · Review at ≥ ' + percent(row.policy.threshold)));
    } else {
      details.append(cell('p', 'DRUSEN score · ' + percent(row.probabilities[2]), 'decision'),
        cell('p', 'Offline only · Withheld from release'));
    }
    if (!row.has_activation) details.append(cell('p', 'No positive activation. Showing the source image.'));
  }
  section.append(header, visual, details);
  return section;
}

async function compareModels() {
  if (!imageFile || $('compare-models').disabled) return;
  const version = ++imageVersion;
  const body = new FormData();
  body.append('file', imageFile);
  body.append('task', task);
  clearComparison();
  setAnalysisPending(true);
  $('viewer-loading-title').textContent = 'Comparing three models';
  $('viewer-loading-message').textContent = 'Processing the same image with each checkpoint.';
  setNotice('');
  try {
    const data = await requestJson('/api/compare', {method: 'POST', body});
    if (version !== imageVersion) return;
    if (data.task !== task || data.results.length !== 3) throw new Error('Incomplete comparison.');
    const cards = data.results.map(comparisonCard);
    await Promise.all(cards.map(card => card.querySelector('img').decode()));
    if (version !== imageVersion) return;
    $('comparison-cards').replaceChildren(...cards);
    $('comparison-context').textContent = tasks[task].name + ' · Same input · Three independent outputs · Offline research';
    $('comparison-note').textContent = {
      pneumonia: 'Heatmaps explain the ordinary class. Alerts use each model’s own threshold fitted for 98% calibration sensitivity.',
      skin: 'Heatmaps explain the upright class. Review includes every ordinary melanoma call plus scores meeting the four-rotation threshold.',
      brain: 'White pixels show predicted foreground at a 0.50 threshold. Coverage describes this slice only.',
      oct: 'Offline research only. Single-model OCT prediction is disabled. For routed CNV and DRUSEN calls, the specialist heatmap explains the pair decision margin.'
    }[task];
    $('comparison').hidden = false;
    $('comparison-cards').scrollLeft = 0;
    $('comparison').focus({preventScroll: true});
    $('comparison').scrollIntoView({block: 'start', behavior: 'instant'});
  } catch (error) {
    if (version === imageVersion) setNotice(error.message, true);
  } finally {
    if (version === imageVersion) setAnalysisPending(false);
  }
}

async function analyze() {
  if (!imageFile || $('run-analysis').disabled) return;
  const version = ++imageVersion;
  const body = new FormData();
  body.append('file', imageFile);
  body.append('task', task);
  setAnalysisPending(true);
  setNotice('');
  try {
    const data = await requestJson('/api/predict', {method: 'POST', body});
    if (version !== imageVersion) return;
    const segment = data.task === 'brain';
    const score = segment ? data.foreground_fraction : data.confidence;
    $('prediction-label').textContent = segment
      ? (score === 0 ? 'No foreground predicted' : 'Segmentation complete')
      : data.class;
    const policyResult = $('policy-result');
    policyResult.hidden = !offline || segment;
    if (typeof data.pneumonia_alert === 'boolean') {
      policyResult.textContent = (data.pneumonia_alert ? 'Alert' : 'No alert') + ' · Pneumonia score ' + percent(data.probabilities[1], 4);
    } else if (typeof data.melanoma_review === 'boolean') {
      policyResult.textContent = (data.melanoma_review ? 'Refer for review' : 'No review flag') + ' · Rotation mean ' + percent(data.rotation_mean);
    }
    $('score-name').textContent = segment ? 'Mask coverage' : offline ? 'Ordinary class probability' : 'Calibrated model probability';
    $('score-value').textContent = percent(score);
    $('score-progress').value = score;
    $('mask-score').hidden = !segment || !Number.isFinite(data.mean_foreground_score);
    $('mask-score-value').textContent = percent(data.mean_foreground_score);
    $('score-note').textContent = segment
      ? (Number.isFinite(data.mean_foreground_score)
          ? 'The mean score describes the pixels inside the mask. It does not estimate the chance that the entire mask is correct.'
          : 'No pixels met the lesion threshold, so there is no mean score to report.')
      : 'Temperature-scaled on separate development data. This model probability is not diagnostic certainty; external calibration is unmeasured.';
    $('output-empty').hidden = true;
    $('output-result').hidden = false;
    const visual = segment ? data.mask_b64 : data.gradcam_b64;
    outputUrl = undefined;
    if (visual) {
      const preview = new Image();
      preview.src = 'data:image/png;base64,' + visual;
      await preview.decode();
      if (version !== imageVersion) return;
      outputUrl = preview.src;
    }
    setNotice(outputUrl ? '' : tasks[task].layer + ' could not be generated. Select it to retry.', !outputUrl);
    showLayer(outputUrl ? 'output' : 'original');
  } catch (error) {
    if (version === imageVersion) setNotice(error.message, true);
  } finally {
    if (version === imageVersion) setAnalysisPending(false);
  }
}

function chooseFile(file) {
  if (!file) return;
  if (file.size > 16 * 1024 * 1024) {
    setNotice('Choose a file smaller than 16 MB.', true);
    return;
  }
  setFile(file, 'Uploaded image');
}

function cell(tag, value, className = '') {
  const element = document.createElement(tag);
  element.textContent = value;
  if (className) element.className = className;
  if (tag === 'th') element.scope = 'row';
  return element;
}

function table(container, headings, rows, label) {
  const element = document.createElement('table');
  element.setAttribute('aria-label', label);
  const header = element.createTHead().insertRow();
  for (const heading of headings) {
    const title = cell('th', heading);
    title.scope = 'col';
    header.append(title);
  }
  const body = element.createTBody();
  for (const row of rows) body.insertRow().append(...row);
  container.replaceChildren(element);
}

function drawTrainingChart() {
  const canvas = $('history-chart');
  const width = canvas.clientWidth;
  if (!trainingHistory || !width) return;
  const height = canvas.clientHeight;
  const scale = window.devicePixelRatio || 1;
  canvas.width = width * scale;
  canvas.height = height * scale;
  const ctx = canvas.getContext('2d');
  ctx.scale(scale, scale);

  const left = 38;
  const right = width - 16;
  const top = 12;
  const bottom = height - 30;
  const epochs = trainingHistory.train_metric.length;
  const x = index => epochs === 1 ? (left + right) / 2 : left + index * (right - left) / (epochs - 1);
  const y = score => bottom - score * (bottom - top);
  ctx.font = '11px Segoe UI, sans-serif';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#5c665e';
  ctx.strokeStyle = '#dfe1d9';
  for (const tick of [0, .25, .5, .75, 1]) {
    ctx.fillText(percent(tick, 0), 0, y(tick));
    ctx.beginPath();
    ctx.moveTo(left, y(tick));
    ctx.lineTo(right, y(tick));
    ctx.stroke();
  }
  ctx.textAlign = 'center';
  const labelStep = Math.max(1, Math.ceil(epochs / Math.max(1, Math.floor((right - left) / 42))));
  for (let index = 0; index < epochs; index += labelStep) {
    ctx.fillText(String(index + 1), x(index), bottom + 11);
  }
  ctx.fillText('Epoch', (left + right) / 2, height - 5);

  for (const [series, color, dash] of [
    [trainingHistory.train_metric, '#294d40', []],
    [trainingHistory.val_metric, '#986039', [5, 4]],
  ]) {
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2;
    ctx.setLineDash(dash);
    ctx.beginPath();
    series.forEach((score, index) => {
      if (index === 0) ctx.moveTo(x(index), y(score));
      else ctx.lineTo(x(index), y(score));
    });
    ctx.stroke();
    series.forEach((score, index) => {
      ctx.beginPath();
      ctx.arc(x(index), y(score), 3, 0, 2 * Math.PI);
      ctx.fill();
    });
  }
}

function renderMaskOverlap(data) {
  const lesionCount = data.n_foreground_samples ?? data.n_foreground_slices;
  const annotated = Number.isFinite(lesionCount)
    ? 'Lesion slices · ' + numeric.format(lesionCount)
    : 'Lesion slices';
  $('overlap-chart').replaceChildren(...[
    ['All slices · ' + numeric.format(data.n_samples), data.dice],
    [annotated, data.dice_foreground],
  ].map(([label, score]) => {
    const row = document.createElement('div');
    row.className = 'overlap-row';
    const caption = document.createElement('div');
    caption.className = 'score-label';
    caption.append(cell('span', label), cell('strong', percent(score)));
    row.append(caption);
    if (Number.isFinite(score)) {
      const bar = document.createElement('progress');
      bar.max = 1;
      bar.value = score;
      bar.setAttribute('aria-label', 'Mean Dice for ' + label);
      row.append(bar);
    }
    return row;
  }));
}

async function refreshEvaluation() {
  const version = ++evaluationVersion;
  const selected = task;
  $('evaluation-context').textContent = 'Loading held-out results…';
  const [report, history] = await Promise.allSettled([
    requestJson('/api/evaluate/' + selected),
    requestJson('/api/history/' + selected),
  ]);
  if (version !== evaluationVersion) return;
  if (selected === 'oct') {
    octReviewed = report.status === 'fulfilled';
    if (!analyzing) setAnalysisPending(false);
    $('output-empty').lastElementChild.textContent = octReviewed
      ? 'Run analysis to see the prediction and its Grad-CAM visualization.'
      : 'OCT predictions require a reviewed checkpoint and its matching calibration report.';
  }

  $('metrics').hidden = report.status !== 'fulfilled';
  $('metrics').classList.toggle('brain-metrics', selected === 'brain');
  $('matrix-panel').hidden = true;
  $('brain-evaluation').hidden = true;
  if (report.status === 'fulfilled') {
    const data = report.value;
    $('evaluation-context').textContent = tasks[selected].name + ' · ' + (data.evaluation_population || 'Internal test') + ' · ' + numeric.format(data.n_samples) + ' samples · ' + (data.training_status?.status || 'Training status unavailable');
    const scores = selected === 'brain'
      ? [['Patient Dice', percent(data.patient_dice)], ['Lesion-slice Dice', percent(data.dice_foreground)], ['Lesion-slice IoU', percent(data.iou_foreground)], ['Empty on lesion slices', percent(data.positive_slices_empty_prediction / data.n_foreground_samples)]]
      : [['Accuracy', percent(data.accuracy)], ['Balanced accuracy', percent(data.balanced_accuracy)], ['Macro F1', percent(data.f1)], ['AUC-ROC', percent(data.auc_roc)], ['Calibration error · ECE', percent(data.calibration?.ece_10_equal_width_top_label)]];
    if (data.operating && selected === 'pneumonia') {
      const op = data.operating;
      scores.splice(0, scores.length, ['Alert accuracy', percent(op.accuracy)], ['Sensitivity', percent(op.sensitivity)],
        ['Specificity', percent(op.specificity)], ['False alerts', op.fp], ['Missed', op.fn], ['Ordinary accuracy', percent(data.accuracy)]);
    } else if (data.operating && selected === 'skin') {
      scores.splice(1, 0, ['Review sensitivity', percent(data.operating.sensitivity)], ['False per 100 non-melanomas', data.operating.false_per_100_negative.toFixed(2)]);
    } else if (selected === 'skin') {
      scores.splice(1, 0, ['Melanoma sensitivity', percent(data.melanoma_sensitivity)]);
    }
    $('metrics').replaceChildren(...scores.map(([name, score]) => {
      const entry = document.createElement('div');
      entry.className = 'metric';
      entry.append(cell('dt', name), cell('dd', score));
      return entry;
    }));
    if (selected === 'brain') {
      renderMaskOverlap(data);
      $('brain-evaluation').hidden = false;
    } else if (data.confusion_matrix) {
      const alertPolicy = selected === 'pneumonia' && data.operating;
      const classes = tasks[selected].classes;
      const matrix = alertPolicy ? [[alertPolicy.tn, alertPolicy.fp], [alertPolicy.fn, alertPolicy.tp]] : data.confusion_matrix;
      const title = alertPolicy ? 'Alert decisions · 98% target' : data.operating ? 'Ordinary classification' : 'Confusion matrix';
      $('matrix-title').textContent = title;
      const rows = matrix.map((counts, index) => [
        cell('th', classes[index]),
        ...counts.map((count, col) => cell('td', numeric.format(count), col === index ? 'number matrix-hit' : 'number')),
      ]);
      const decisions = alertPolicy ? ['No alert', 'Alert'] : classes;
      table($('matrix-table'), ['Actual', ...decisions], rows, title);
      $('matrix-panel').hidden = false;
    }
  } else {
    $('evaluation-context').textContent = report.reason.message;
  }

  trainingHistory = history.status === 'fulfilled' ? history.value : undefined;
  $('history-panel').hidden = !trainingHistory?.train_metric.length;
  if (!$('history-panel').hidden) {
    const data = trainingHistory;
    const metric = selected === 'brain' ? 'patient Dice' : ((selected === 'skin' || selected === 'oct') ? 'macro F1' : 'balanced accuracy');
    $('history-caption').textContent = metric + ' by epoch' + (selected === 'brain' ? ' · training: slice Dice; validation: patient Dice' : '');
    const rows = data.train_metric.map((score, index) => [
      cell('th', index + 1), cell('td', percent(score), 'number'),
      cell('td', percent(data.val_metric[index]), 'number'),
      cell('td', decimal(data.val_loss[index]), 'number'),
    ]);
    table($('history-table'), ['Epoch', 'Train ' + (selected === 'brain' ? 'slice Dice' : metric), 'Validation ' + metric, 'Validation loss'], rows, 'Training history');
    drawTrainingChart();
  }
}

async function loadDatasets() {
  try {
    const datasets = await requestJson('/api/datasets');
    const rows = datasets.map(dataset => {
      const source = document.createElement('a');
      source.href = dataset.url;
      source.textContent = dataset.source + ' ↗';
      const link = cell('td', '');
      link.append(source);
      return [cell('th', dataset.name), cell('td', dataset.task), cell('td', dataset.size), link];
    });
    table($('dataset-table'), ['Dataset', 'Task', 'Size', 'Source'], rows, 'Public imaging datasets');
  } catch (error) {
    $('dataset-table').firstElementChild.textContent = error.message;
  }
}

async function loadRuntime() {
  try {
    const data = await requestJson('/api/status');
    $('runtime-dot').classList.add('online');
    $('runtime-status').textContent = data.gpu.available ? 'GPU available' : 'CPU runtime';
    $('runtime-device').textContent = data.gpu.available ? data.gpu.name.replace(/^NVIDIA /, '') : 'Local PyTorch';
  } catch {
    $('runtime-status').textContent = 'Runtime unavailable';
  }
}

for (const button of document.querySelectorAll('[data-task]')) {
  button.addEventListener('click', () => {
    if (task === button.dataset.task) return;
    task = button.dataset.task;
    if (task === 'oct') octReviewed = false;
    for (const item of document.querySelectorAll('[data-task]')) {
      item.setAttribute('aria-pressed', item === button);
    }
    loadExample();
    refreshEvaluation();
  });
}

function updateNavigation() {
  const target = location.hash || '#analysis';
  for (const link of document.querySelectorAll('.nav-link')) {
    const active = link.hash === target;
    link.classList.toggle('active', active);
    if (active) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}
window.addEventListener('hashchange', updateNavigation);
updateNavigation();

$('file-input').addEventListener('change', event => {
  chooseFile(event.target.files[0]);
  event.target.value = '';
});
const drop = $('drop-zone');
drop.addEventListener('dragover', event => {
  event.preventDefault();
  drop.classList.add('dragging');
});
drop.addEventListener('dragleave', () => drop.classList.remove('dragging'));
drop.addEventListener('drop', event => {
  event.preventDefault();
  drop.classList.remove('dragging');
  chooseFile(event.dataTransfer.files[0]);
});
$('original-view').addEventListener('click', () => showLayer('original'));
$('output-view').addEventListener('click', () => {
  if (outputUrl) showLayer('output');
  else analyze();
});
$('use-example').addEventListener('click', loadExample);
$('run-analysis').addEventListener('click', analyze);
if (offline) {
  $('compare-models').addEventListener('click', compareModels);
  $('close-comparison').addEventListener('click', () => {
    clearComparison();
    $('compare-models').focus();
  });
}
$('refresh-evaluation').addEventListener('click', refreshEvaluation);
new ResizeObserver(drawTrainingChart).observe($('history-chart'));

loadExample();
refreshEvaluation();
loadDatasets();
loadRuntime();
