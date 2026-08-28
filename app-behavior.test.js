const test = require('node:test');
const assert = require('node:assert/strict');

const { createDeferred, loadApp } = require('./helpers/fake-dom.js');

const VALID_RECYCLABLE = {
  key: 'recyclable',
  category: '可回收物',
  label: '塑料瓶',
  confidence: 0.92,
  bin: '自定义蓝桶',
  tip: '自定义处理提示',
  steps: ['自定义步骤']
};

async function selectAndClassify(app, file, result = VALID_RECYCLABLE) {
  app.setGlobal('__testFile', file);
  app.run('handleSelectedFile(globalThis.__testFile)');
  app.setClassifier(async () => result);
  app.setExplainer(async (_classification, question) => question ? `回答：${question}` : '初始说明');
  await app.run('runClassification()');
}

test('initializes without window.lucide', () => {
  const app = loadApp({ window: { lucide: undefined } });
  assert.equal(app.document.getById('resultPanel').dataset.state, 'empty');
  assert.equal(app.document.getById('classifyButton').textContent, '开始识别');
});

test('loads a real PNG sample from the server and classifies it', async () => {
  let requestedUrl;
  const app = loadApp({
    window: {
      fetch: async (url) => {
        requestedUrl = url;
        return {
          ok: true,
          async blob() {
            return new app.Blob(['png-bytes'], { type: 'image/png' });
          }
        };
      }
    }
  });
  let request;
  app.setClassifier(async (received) => {
    request = received;
    return VALID_RECYCLABLE;
  });
  app.setExplainer(async () => '初始说明');

  await app.run('useSampleImage()');
  await app.run('runClassification()');

  assert.ok(request.file instanceof app.Blob);
  assert.equal(await request.file.text(), 'png-bytes');
  assert.equal(request.descriptor.name, 'sample_fruit_scraps.png');
  assert.equal(request.descriptor.type, 'image/png');
  assert.equal(requestedUrl, './demo_samples/sample_fruit_scraps.png');
});

test('passes the original uploaded File to the classifier', async () => {
  const app = loadApp();
  const file = app.createFile('upload.png');
  let request;
  app.setGlobal('__testFile', file);
  app.run('handleSelectedFile(globalThis.__testFile)');
  app.setClassifier(async (received) => {
    request = received;
    return VALID_RECYCLABLE;
  });
  app.setExplainer(async () => '初始说明');

  await app.run('runClassification()');

  assert.equal(request.file, file);
  assert.equal(request.descriptor.name, 'upload.png');
});

test('default classifier posts image bytes to the backend API', async () => {
  const calls = [];
  const app = loadApp({
    window: {
      fetch: async (url, options) => {
        calls.push({ url, options, bodyText: await new app.Blob([options.body]).text() });
        return {
          ok: true,
          async json() {
            return {
              ok: true,
              result: {
                key: 'hazardous',
                category: '有害垃圾',
                label: '电池',
                confidence: 0.93,
                bin: '红色有害垃圾桶',
                tip: '单独投放',
                steps: ['保持完整']
              }
            };
          }
        };
      }
    }
  });

  const result = await app.run('classifyImage({ file: new File(["abc"], "电池.png", { type: "image/png" }), descriptor: { name: "电池.png" } })');

  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, '/api/classify');
  assert.equal(calls[0].options.method, 'POST');
  assert.equal(calls[0].options.headers['Content-Type'], 'image/png');
  assert.equal(calls[0].options.headers['X-Filename'], encodeURIComponent('电池.png'));
  assert.equal(calls[0].bodyText, 'abc');
  assert.equal(result.key, 'hazardous');
});

test('default explainer posts result and question to the backend API', async () => {
  const calls = [];
  const app = loadApp({
    window: {
      fetch: async (url, options) => {
        calls.push({ url, body: JSON.parse(options.body) });
        return {
          ok: true,
          async json() {
            return {
              ok: true,
              answer: '后端讲解',
              assistant: {
                category: '可回收物',
                explanation: '后端讲解',
                disposal_tips: '清空后投放',
                sources: ['05_faq.md'],
                status: 'ok'
              }
            };
          }
        };
      }
    }
  });

  const answer = await app.run('explainResult({ category: "可回收物", confidence: 0.91, label: "塑料瓶" }, "需要清洗吗？")');

  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, '/api/explain');
  assert.equal(calls[0].body.question, '需要清洗吗？');
  assert.equal(calls[0].body.result.category, '可回收物');
  assert.equal(answer, '后端讲解');
  assert.equal(app.run('state.lastAssistant.category'), '可回收物');
});

test('routes malformed and unknown service results to the retry error state', async () => {
  for (const result of [
    { category: '建筑垃圾', confidence: 0.91 },
    { key: 'recyclable', confidence: '0.91' }
  ]) {
    const app = loadApp();
    const file = app.createFile('bottle.png');
    await selectAndClassify(app, file, result);

    assert.equal(app.document.getById('resultPanel').dataset.state, 'error');
    assert.equal(app.document.getById('retryButton').hidden, false);
    assert.equal(app.run('state.result'), null);
    assert.equal(app.run('state.history.length'), 0);
  }
});

test('uses profile fallbacks for every empty optional service field', async () => {
  const app = loadApp();
  await selectAndClassify(app, app.createFile('opaque-name.png'), {
    key: 'hazardous',
    confidence: 0.88,
    label: '',
    bin: '',
    tip: '',
    steps: []
  });

  assert.equal(app.document.getById('itemLabel').textContent, '电池、灯管、过期药品等');
  assert.equal(app.document.getById('binText').textContent, '红色有害垃圾桶');
  assert.equal(app.document.getById('tipText').textContent, '请保持完整，不要拆解或与其他垃圾混投。');
  assert.deepEqual(
    app.document.getById('resultSteps').children.map((item) => item.textContent),
    ['确认电池没有破损或漏液', '用原包装或纸张单独收纳', '投放至有害垃圾收集点']
  );
});

test('renders confidence below 0.60 as provisional without history or disposal claims', async () => {
  const app = loadApp();
  await selectAndClassify(app, app.createFile('item.png'), {
    key: 'residual',
    category: '其他垃圾',
    label: '污染纸巾',
    confidence: 0.59,
    bin: '黑色其他垃圾桶',
    tip: '直接投入其他垃圾桶',
    steps: ['投入其他垃圾桶']
  });

  assert.equal(app.document.getById('modeBadge').textContent, '待确认');
  assert.equal(app.document.getById('categoryText').textContent, '可能是其他垃圾');
  assert.equal(app.document.getById('itemLabel').textContent, '污染纸巾（待确认）');
  assert.doesNotMatch(app.document.getById('binText').textContent, /黑色|其他垃圾桶/);
  assert.match(app.document.getById('tipText').textContent, /重新拍摄/);
  assert.deepEqual(
    app.document.getById('resultSteps').children.map((item) => item.textContent),
    ['换一个角度重新拍摄', '保证光线充足、避免阴影', '让物品完整居中并占据画面主体']
  );
  assert.doesNotMatch(app.document.getById('answerBox').textContent, /属于其他垃圾|识别为其他垃圾/);
  assert.equal(app.run('state.history.length'), 0);

  app.setExplainer(app.run('explainResult'));
  await app.run('handleQuickQuestion("应该投到哪里？")');
  assert.doesNotMatch(app.document.getById('answerBox').textContent, /属于其他垃圾|投入其他垃圾桶/);
});

test('updates the confidence progressbar value and accessible label', async () => {
  const app = loadApp();
  await selectAndClassify(app, app.createFile('item.png'));
  const ring = app.document.getById('confidenceRing');

  assert.equal(ring.getAttribute('aria-valuenow'), '92');
  assert.equal(ring.getAttribute('aria-label'), '识别置信度 92%');
});

test('clears a rejected picker value while preserving an existing valid preview state', async () => {
  const app = loadApp();
  await selectAndClassify(app, app.createFile('valid.png'));
  const input = app.document.getById('imageInput');
  input.value = 'C:\\fakepath\\invalid.txt';
  app.setGlobal('__invalidFile', { name: 'invalid.txt', type: 'text/plain', size: 10 });

  const accepted = app.run('handleSelectedFile(globalThis.__invalidFile)');

  assert.equal(accepted, false);
  assert.equal(input.value, '');
  assert.equal(app.document.uploadCard.dataset.state, 'selected');
  assert.equal(app.document.getById('previewStage').hidden, false);
  assert.equal(app.document.getById('resultPanel').dataset.state, 'success');
  assert.match(app.document.getById('uploadError').textContent, /JPG/);
});

test('recognition button cycles through initial, analyzing, repeat, and reset labels', async () => {
  const app = loadApp();
  const deferred = createDeferred();
  const button = app.document.getById('classifyButton');
  app.setGlobal('__testFile', app.createFile('item.png'));
  app.run('handleSelectedFile(globalThis.__testFile)');
  app.setClassifier(() => deferred.promise);
  app.setExplainer(async () => '初始说明');

  const classification = app.run('runClassification()');
  assert.equal(button.textContent, '正在分析…');
  deferred.resolve(VALID_RECYCLABLE);
  await classification;
  assert.equal(button.textContent, '再次识别');
  app.run('resetApp()');
  assert.equal(button.textContent, '开始识别');
});

test('stale classification cannot restore a result after replacement or reset', async () => {
  for (const invalidate of ['replace', 'reset']) {
    const app = loadApp();
    const deferred = createDeferred();
    app.setGlobal('__firstFile', app.createFile('first.png'));
    app.run('handleSelectedFile(globalThis.__firstFile)');
    app.setClassifier(() => deferred.promise);
    const pending = app.run('runClassification()');

    if (invalidate === 'replace') {
      app.setGlobal('__secondFile', app.createFile('second.png'));
      app.run('handleSelectedFile(globalThis.__secondFile)');
    } else {
      app.run('resetApp()');
    }
    deferred.resolve(VALID_RECYCLABLE);
    await pending;

    assert.equal(app.run('state.result'), null);
    assert.equal(app.document.getById('resultPanel').dataset.state, 'empty');
  }
});

test('a stale answer cannot overwrite a newer answer', async () => {
  const app = loadApp();
  await selectAndClassify(app, app.createFile('item.png'));
  const first = createDeferred();
  const second = createDeferred();
  app.setExplainer((_result, question) => question === 'first' ? first.promise : second.promise);

  const firstRequest = app.run('handleQuickQuestion("first")');
  const secondRequest = app.run('handleQuickQuestion("second")');
  second.resolve('newer answer');
  await secondRequest;
  first.resolve('stale answer');
  await firstRequest;

  assert.equal(app.document.getById('answerBox').textContent, 'newer answer');
});

test('revokes dropped blob URLs while retaining history and current preview URLs', async () => {
  const app = loadApp();
  const urls = [];
  for (let index = 1; index <= 6; index += 1) {
    await selectAndClassify(app, app.createFile(`item-${index}.png`), {
      ...VALID_RECYCLABLE,
      label: `item-${index}`
    });
    urls.push(app.run('state.previewUrl'));
    if (index === 2) assert.equal(app.revokedUrls.includes(urls[0]), false);
  }

  assert.equal(app.revokedUrls.includes(urls[0]), true);
  assert.equal(app.revokedUrls.includes(urls[5]), false);
  assert.equal(app.revokedUrls.includes(urls[4]), false);
});

test('renders hostile filenames and questions literally through text content', async () => {
  const app = loadApp();
  const hostileFilename = '<img src=x onerror=alert(1)>.png';
  const hostileQuestion = '<script>globalThis.pwned = true</script>';
  const file = app.createFile(hostileFilename);
  app.setGlobal('__hostileFile', file);
  app.run('handleSelectedFile(globalThis.__hostileFile)');

  assert.equal(app.document.getById('fileName').textContent, hostileFilename);
  assert.equal(app.run('globalThis.pwned'), undefined);

  app.setClassifier(async () => VALID_RECYCLABLE);
  await app.run('runClassification()');
  app.setGlobal('__hostileQuestion', hostileQuestion);
  await app.run('handleQuickQuestion(globalThis.__hostileQuestion)');

  assert.match(app.document.getById('answerBox').textContent, /<script>/);
  assert.equal(app.run('globalThis.pwned'), undefined);
});
