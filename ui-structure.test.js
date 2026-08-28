const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const assert = require('node:assert/strict');

const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
const css = fs.readFileSync(path.join(__dirname, '..', 'styles.css'), 'utf8');
const app = fs.readFileSync(path.join(__dirname, '..', 'app.js'), 'utf8');

function hasId(id) {
  return new RegExp(`\\bid=["']${id}["']`).test(html);
}

test('provides the product app DOM contract', () => {
  const markers = [
    'app-navigation',
    'recognition-workbench',
    'aria-live',
    'quick-question',
    'history-list',
    'uploadSurface',
    'resultPanel',
    'statusMessage',
    'resultContent',
    'resultLoading',
    'resultError',
    'replaceButton',
    'removeButton',
    'retryButton',
    'toast'
  ];

  for (const marker of markers) {
    assert.match(html, new RegExp(marker), `missing ${marker}`);
  }

  for (const id of [
    'imageInput',
    'uploadEmpty',
    'previewStage',
    'previewImage',
    'fileName',
    'fileMeta',
    'uploadError',
    'sampleButton',
    'classifyButton',
    'resultEmpty',
    'resultCategoryIcon',
    'categoryText',
    'itemLabel',
    'confidenceText',
    'confidenceRing',
    'confidenceNote',
    'binText',
    'tipText',
    'resultSteps',
    'answerBox',
    'quickQuestions',
    'questionForm',
    'questionInput',
    'questionSubmit',
    'guide',
    'history',
    'historyList',
    'resetButton'
  ]) {
    assert.equal(hasId(id), true, `missing #${id}`);
  }

  assert.match(html, /<aside\b[^>]*class=["'][^"']*app-navigation/, 'missing app navigation');
  assert.match(html, /<section\b[^>]*class=["'][^"']*recognition-workbench/, 'missing workbench');
  assert.match(html, /<label\b[^>]*id=["']uploadSurface["'][\s\S]*?<input\b[^>]*id=["']imageInput["']/);
  assert.match(html, /id=["']resultPanel["'][^>]*aria-live=["']polite["']/);
  assert.match(html, /id=["']uploadError["'][^>]*aria-live=/);
  assert.match(html, /id=["']statusMessage["'][^>]*aria-live=["']polite["']/);
  assert.match(html, /id=["']toast["'][^>]*role=["']status["']/);
  assert.match(html, /id=["']classifyButton["'][^>]*disabled/);
  assert.match(html, /id=["']questionSubmit["'][^>]*disabled/);
  assert.match(html, /id=["']confidenceRing["'][^>]*role=["']progressbar["']/);
  assert.match(html, /id=["']confidenceRing["'][^>]*aria-valuemin=["']0["']/);
  assert.match(html, /id=["']confidenceRing["'][^>]*aria-valuemax=["']100["']/);

  const localLucide = html.indexOf('<script src="./assets/vendor/lucide.min.js"></script>');
  const logicScript = html.indexOf('<script src="./logic.js"></script>');
  const appScript = html.indexOf('<script src="./app.js"></script>');
  assert.ok(localLucide >= 0, 'missing local Lucide script');
  assert.ok(localLucide < logicScript && logicScript < appScript, 'local scripts are in the wrong order');
  assert.doesNotMatch(html, /<script\b[^>]*src=["']https?:\/\//, 'runtime CDN script remains');

  const forbiddenCopy = /默认接口|模拟数据|同学\s*[ABC]|答辩|团队模块|前端集成|接口联调/;
  assert.doesNotMatch(html, forbiddenCopy, 'contains forbidden project-process copy');
});

test('keeps an equal count of the scattered background categories', () => {
  for (const category of ['recyclable', 'hazardous', 'food', 'residual']) {
    const stamps = html.match(new RegExp(`class=["'][^"']*pattern-stamp\\s+${category}[^"']*["']`, 'g')) ?? [];
    assert.equal(stamps.length, 6, `${category} stamps should appear six times`);
  }
});

test('provides the visual system and responsive CSS contract', () => {
  const markers = [
    '--recyclable',
    '--hazardous',
    '--food',
    '--residual',
    '--panel-radius: 8px',
    'backdrop-filter',
    'prefers-reduced-motion',
    '@media (max-width: 720px)',
    '.pattern-stamp:nth-child(24)',
    'min-height: 44px'
  ];

  for (const marker of markers) {
    assert.match(css, new RegExp(marker.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')), `missing ${marker}`);
  }
});

test('reserves rotating animation for the opening loader', () => {
  assert.doesNotMatch(css, /control-spin/, 'control and result indicators must not spin');

  const keyframes = [...css.matchAll(/@keyframes\s+([\w-]+)\s*\{([\s\S]*?)\n\}/g)];
  const rotatingAnimations = keyframes
    .filter(([, , body]) => /rotate\s*\(/.test(body))
    .map(([, name]) => name);

  assert.deepEqual(rotatingAnimations, ['recycle-spin']);
  assert.match(css, /@keyframes\s+state-pulse\s*\{[\s\S]*?opacity:/);
});

test('locks reviewed contrast and category icon visibility markers', () => {
  assert.match(css, /--focus:\s*oklch\(0\.38\s+0\.11\s+155\)/);
  assert.match(css, /outline:\s*3px\s+solid\s+var\(--focus\)/);
  assert.doesNotMatch(css, /outline(?:-color)?:\s*[^;]*var\(--focus\)[^;]*\//);
  assert.match(css, /\.pattern-stamp\s*\{[\s\S]*?opacity:\s*0\.18;[\s\S]*?\}/);
  assert.match(css, /--tile-color:\s*var\(--recyclable\)/);
  assert.match(css, /--tile-color:\s*var\(--hazardous\)/);
  assert.match(css, /--tile-color:\s*var\(--food\)/);
  assert.match(css, /--tile-color:\s*var\(--residual\)/);
  assert.match(css, /\.category-legend img,[\s\S]*?\.guide-list img\s*\{[\s\S]*?background:\s*var\(--tile-color\)/);
  assert.match(css, /#resultCategoryIcon,[\s\S]*?\.classification-icon\s*\{[\s\S]*?background:\s*var\(--category\)/);
  assert.match(css, /#modeBadge\s*\{[\s\S]*?color:\s*var\(--ink\)/);
});

test('guards Task 4 asynchronous workflows and consumes reviewed state hooks', () => {
  assert.match(app, /workflowRequestToken:\s*0/);
  assert.match(app, /answerRequestToken:\s*0/);
  assert.match(app, /function\s+invalidateWorkflow\s*\(/);
  assert.match(app, /state\.workflowRequestToken\s*\+=\s*1/);
  assert.match(app, /function\s+isCurrentWorkflow\s*\(/);
  assert.match(app, /const\s+workflowToken\s*=\s*state\.workflowRequestToken/);
  assert.match(app, /state\.answerRequestToken\s*\+=\s*1/);
  assert.match(app, /const\s+answerToken\s*=\s*state\.answerRequestToken/);

  assert.match(app, /nodes\.resultPanel\.dataset\.state\s*=\s*"empty"/);
  assert.match(app, /nodes\.resultPanel\.dataset\.state\s*=\s*"loading"/);
  assert.match(app, /nodes\.resultPanel\.dataset\.state\s*=\s*"error"/);
  assert.match(app, /nodes\.resultPanel\.dataset\.state\s*=\s*"success"/);
  assert.match(app, /nodes\.uploadCard\.dataset\.state\s*=\s*"empty"/);
  assert.match(app, /nodes\.uploadCard\.dataset\.state\s*=\s*"selected"/);
  assert.match(app, /nodes\.uploadCard\.dataset\.state\s*=\s*"error"/);

  assert.match(app, /const\s+droppedRecords\s*=\s*state\.history\.slice\(5\)/);
  assert.match(app, /revokeDroppedHistoryUrls\(droppedRecords\)/);
  assert.match(app, /matchMedia\("\(prefers-reduced-motion: reduce\)"\)/);
  assert.match(app, /behavior:\s*prefersReducedMotion\(\)\s*\?\s*"auto"\s*:\s*"smooth"/);
  assert.match(app, /sample_fruit_scraps\.png/);
  assert.doesNotMatch(app, /image\/svg\+xml/);

  assert.match(app, /function\s+getProfileForClassification\s*\(/);
  assert.match(app, /candidate\.key\s*===\s*normalized\.key/);
  assert.match(app, /label:\s*normalized\.label\s*\|\|\s*profile\.label/);
  assert.match(app, /bin:\s*normalized\.bin\s*\|\|\s*profile\.bin/);
  assert.match(app, /tip:\s*normalized\.tip\s*\|\|\s*profile\.tip/);
  assert.match(app, /steps:\s*normalized\.steps\.length\s*\?\s*normalized\.steps\s*:\s*profile\.steps/);
});

test('locks Task 6 live-browser visual QA fixes', () => {
  assert.match(css, /--z-background:\s*0;/);
  assert.match(css, /--z-base:\s*1;/);
  assert.match(css, /--surface:\s*oklch\(0\.99\s+0\.004\s+165\s*\/\s*0\.(?:5[6-9]|60)\)/);
  assert.match(css, /--surface-strong:\s*oklch\(1\s+0\s+0\s*\/\s*0\.(?:8[0-4])\)/);
  assert.match(css, /--glass-blur:\s*28px;/);
  assert.match(css, /@supports not \(\(backdrop-filter:/);
  assert.match(css, /background:\s*oklch\(0\.985\s+0\.005\s+165\s*\/\s*0\.97\)/);
  assert.match(css, /\.pattern-stamp\s*\{[\s\S]*?padding:\s*[67]px;[\s\S]*?border:\s*1px\s+solid\b[\s\S]*?border-radius:\s*8px;[\s\S]*?background-color:\s*var\(--stamp-color\);[\s\S]*?background-size:\s*(?:6[89]|7[0-4])%;[\s\S]*?box-shadow:/);
  for (const category of ['recyclable', 'hazardous', 'food', 'residual']) {
    assert.match(css, new RegExp(`\\.pattern-stamp\\.${category}\\s*\\{[\\s\\S]*?--stamp-color:\\s*var\\(--${category}\\)`));
  }
  assert.match(css, /\.result-empty-icons img\s*\{[\s\S]*?width:\s*42px;[\s\S]*?height:\s*42px;[\s\S]*?padding:\s*[67]px;[\s\S]*?border-radius:\s*8px;[\s\S]*?opacity:\s*1;/);
  for (const category of ['recyclable', 'hazardous', 'food', 'residual']) {
    assert.match(css, new RegExp(`\\.result-empty-icons img:nth-child\\(\\d+\\)\\s*\\{[\\s\\S]*?--tile-color:\\s*var\\(--${category}\\)`));
  }
  assert.match(css, /\.history-thumbnail\s*\{[\s\S]*?width:\s*44px;[\s\S]*?height:\s*44px;[\s\S]*?flex:\s*none;[\s\S]*?object-fit:\s*cover;[\s\S]*?border-radius:\s*8px;[\s\S]*?border:/);
  assert.match(css, /\.log-item\s*\{[\s\S]*?grid-template-columns:\s*44px\s+minmax\(0,\s*1fr\)\s+auto;[\s\S]*?width:\s*100%;[\s\S]*?min-width:\s*0;[\s\S]*?max-width:\s*100%;/);
  assert.match(css, /\.log-item div\s*\{[\s\S]*?min-width:\s*0;/);
  assert.match(css, /\.log-item\s*>\s*span\s*\{[\s\S]*?flex:\s*none;/);

  assert.match(app, /function\s+formatFileType\s*\(descriptor\)/);
  assert.match(app, /if\s*\(descriptor\.sample\)\s*return\s*["']示例图片["']/);
  assert.match(app, /["']image\/jpeg["']\s*:\s*["']JPG 图片["']/);
  assert.match(app, /["']image\/png["']\s*:\s*["']PNG 图片["']/);
  assert.match(app, /["']image\/webp["']\s*:\s*["']WEBP 图片["']/);
  assert.match(app, /return\s+fileTypes\[descriptor\.type\]\s*\|\|\s*["']图片["']/);
  assert.match(app, /nodes\.fileMeta\.textContent\s*=\s*`\$\{formatFileType\(descriptor\)\}/);
  assert.match(app, /nodes\.confidenceRing\.setAttribute\(\s*["']aria-label["'],\s*`[^`]*\$\{confidencePercent\}%/);
  assert.match(app, /nodes\.confidenceRing\.setAttribute\(\s*["']aria-valuenow["'],\s*String\(confidencePercent\)\s*\)/);
  assert.match(app, /function\s+handleNavigation\s*\(index,\s*event\)/);
  assert.match(app, /if\s*\(event\?\.detail\s*===\s*0\)\s*(?:\{\s*)?target\.focus\(/);
  assert.match(app, /button\.addEventListener\(\s*["']click["'],\s*\(event\)\s*=>\s*handleNavigation\(index,\s*event\)\)/);
});

test('provides the Task 4 state-driven interaction contract', () => {
  for (const functionName of [
    'setAppStatus',
    'renderEmptyResult',
    'renderLoadingResult',
    'renderErrorResult',
    'renderResult',
    'handleQuickQuestion',
    'showToast',
    'handleSelectedFile',
    'removeCurrentImage',
    'resetApp'
  ]) {
    assert.match(app, new RegExp(`function\\s+${functionName}\\s*\\(`), `missing ${functionName}`);
  }

  assert.match(app, /GarbageAppLogic\.validateImage/);
  assert.match(app, /GarbageAppLogic\.normalizeClassification/);
  assert.match(app, /GarbageAppLogic\.getConfidenceLevel/);
  assert.doesNotMatch(app, /console\.log/);
  assert.doesNotMatch(app, /TODO/);
  assert.doesNotMatch(app, /模拟 RAG/);
  assert.doesNotMatch(app, /模拟数据/);
});
