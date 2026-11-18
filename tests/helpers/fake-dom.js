const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { Blob, File } = require('node:buffer');

class FakeClassList {
  constructor(element) {
    this.element = element;
    this.values = new Set();
  }

  add(...names) {
    names.forEach((name) => this.values.add(name));
    this.sync();
  }

  remove(...names) {
    names.forEach((name) => this.values.delete(name));
    this.sync();
  }

  toggle(name, force) {
    const enabled = force === undefined ? !this.values.has(name) : Boolean(force);
    if (enabled) this.values.add(name);
    else this.values.delete(name);
    this.sync();
    return enabled;
  }

  contains(name) {
    return this.values.has(name);
  }

  sync() {
    this.element.className = [...this.values].join(' ');
  }
}

class FakeElement {
  constructor(tagName = 'div', id = '') {
    this.tagName = tagName.toUpperCase();
    this.id = id;
    this.dataset = {};
    this.attributes = new Map();
    this.children = [];
    this.listeners = new Map();
    this.className = '';
    this.classList = new FakeClassList(this);
    this.style = {
      width: '',
      values: new Map(),
      setProperty: (name, value) => this.style.values.set(name, value)
    };
    this.hidden = false;
    this.disabled = false;
    this.value = '';
    this.files = [];
    this.src = '';
    this.alt = '';
    this.tabIndex = 0;
    this._textContent = '';
  }

  get textContent() {
    if (this.children.length) return this.children.map((child) => child.textContent || '').join('');
    return this._textContent;
  }

  set textContent(value) {
    this._textContent = String(value ?? '');
    this.children = [];
  }

  setAttribute(name, value) {
    this.attributes.set(name, String(value));
  }

  getAttribute(name) {
    return this.attributes.has(name) ? this.attributes.get(name) : null;
  }

  removeAttribute(name) {
    this.attributes.delete(name);
    if (name === 'src') this.src = '';
  }

  addEventListener(type, listener) {
    const listeners = this.listeners.get(type) || [];
    listeners.push(listener);
    this.listeners.set(type, listeners);
  }

  dispatch(type, event = {}) {
    const normalized = {
      preventDefault() {},
      target: this,
      detail: 1,
      ...event
    };
    return (this.listeners.get(type) || []).map((listener) => listener(normalized));
  }

  append(...children) {
    this.children.push(...children);
    this._textContent = '';
  }

  replaceChildren(...children) {
    this.children = children;
    this._textContent = '';
  }

  click() {
    return this.dispatch('click');
  }

  focus() {}

  scrollIntoView() {}
}

class FakeDocument {
  constructor() {
    this.body = new FakeElement('body', 'body');
    this.elements = new Map();
    this.uploadCard = new FakeElement('section');
    this.quickQuestions = [
      new FakeElement('button'),
      new FakeElement('button'),
      new FakeElement('button')
    ];
    this.quickQuestions[0].textContent = '需要清洗吗？';
    this.quickQuestions[1].textContent = '包装要分开吗？';
    this.quickQuestions[2].textContent = '还有注意事项吗？';
    this.navigationButtons = [new FakeElement('button'), new FakeElement('button'), new FakeElement('button')];

    for (const id of [
      'introLoader', 'uploadSurface', 'imageInput', 'uploadEmpty', 'previewStage', 'previewImage',
      'fileName', 'fileMeta', 'uploadError', 'replaceButton', 'removeButton', 'sampleButton',
      'classifyButton', 'retryButton', 'resultPanel', 'resultEmpty', 'resultLoading', 'resultError',
      'resultContent', 'resultCategoryIcon', 'categoryText', 'itemLabel', 'confidenceRing',
      'confidenceText', 'confidenceBar', 'confidenceNote', 'binText', 'tipText', 'resultSteps',
      'modeBadge', 'qaModeBadge', 'answerBox', 'quickQuestions', 'questionForm', 'questionInput', 'questionSubmit',
      'historyList', 'logList', 'resetButton', 'statusMessage', 'toast', 'recognize', 'guide', 'history'
    ]) {
      this.elements.set(id, new FakeElement('div', id));
    }
  }

  querySelector(selector) {
    if (selector === '.upload-card, .upload-panel') return this.uploadCard;
    if (selector.startsWith('#')) return this.elements.get(selector.slice(1)) || null;
    return null;
  }

  querySelectorAll(selector) {
    if (selector === '.quick-question') return this.quickQuestions;
    if (selector === '.navigation-button') return this.navigationButtons;
    return [];
  }

  createElement(tagName) {
    return new FakeElement(tagName);
  }

  getById(id) {
    return this.elements.get(id);
  }
}

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

function createFile(name, type = 'image/png', contents = 'image') {
  return new File([contents], name, { type });
}

function loadApp(options = {}) {
  const document = new FakeDocument();
  const revokedUrls = [];
  let nextObjectUrl = 1;
  const fakeUrl = {
    createObjectURL() {
      return `blob:test-${nextObjectUrl++}`;
    },
    revokeObjectURL(url) {
      revokedUrls.push(url);
    }
  };
  const window = {
    GarbageAppLogic: require('../../logic.js'),
    matchMedia: () => ({ matches: true }),
    setTimeout(callback) {
      callback();
      return 1;
    },
    clearTimeout() {},
    ...options.window
  };
  window.window = window;

  const context = vm.createContext({
    Blob,
    File,
    URL: fakeUrl,
    console,
    document,
    encodeURIComponent,
    setTimeout: window.setTimeout,
    clearTimeout: window.clearTimeout,
    window
  });
  context.globalThis = context;

  const appSource = fs.readFileSync(path.join(__dirname, '..', '..', 'app.js'), 'utf8');
  vm.runInContext(appSource, context, { filename: 'app.js' });

  return {
    Blob,
    File,
    document,
    revokedUrls,
    createFile,
    run(expression) {
      return vm.runInContext(expression, context);
    },
    setGlobal(name, value) {
      context[name] = value;
    },
    setClassifier(classifier) {
      context.__testClassifier = classifier;
      vm.runInContext('classifyImage = globalThis.__testClassifier', context);
    },
    setExplainer(explainer) {
      context.__testExplainer = explainer;
      vm.runInContext('explainResult = globalThis.__testExplainer', context);
    }
  };
}

module.exports = { createDeferred, createFile, loadApp };
