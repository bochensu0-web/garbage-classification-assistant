const test = require('node:test');
const assert = require('node:assert/strict');

let GarbageAppLogic = {};
try {
  GarbageAppLogic = require('../logic.js');
} catch (error) {
  if (error.code !== 'MODULE_NOT_FOUND') throw error;
}

test('rejects a non-image file with the supported image prompt', () => {
  assert.deepEqual(
    GarbageAppLogic.validateImage({ type: 'text/plain', size: 100 }),
    { valid: false, message: '请选择 JPG、PNG 或 WEBP 图片' }
  );
});

test('rejects an image larger than 10MB', () => {
  assert.deepEqual(
    GarbageAppLogic.validateImage({ type: 'image/jpeg', size: 10 * 1024 * 1024 + 1 }),
    { valid: false, message: '图片大小不能超过 10MB' }
  );
});

test('accepts supported images at or below 10MB', () => {
  assert.deepEqual(
    GarbageAppLogic.validateImage({ type: 'image/webp', size: 10 * 1024 * 1024 }),
    { valid: true, message: '' }
  );
});

test('maps supported classifier keys and categories to canonical values', () => {
  assert.deepEqual(
    GarbageAppLogic.normalizeClassification({ key: 'recyclable', confidence: 1.4 }),
    {
      valid: true,
      error: '',
      confidence: 1,
      key: 'recyclable',
      category: '可回收物',
      label: '',
      bin: '',
      tip: '',
      steps: []
    }
  );
  assert.deepEqual(
    GarbageAppLogic.normalizeClassification({ category: '厨余垃圾', confidence: -0.2, steps: 'not an array' }),
    {
      valid: true,
      error: '',
      confidence: 0,
      key: 'food',
      category: '厨余垃圾',
      label: '',
      bin: '',
      tip: '',
      steps: []
    }
  );
});

test('rejects unknown, conflicting, and malformed classifier results explicitly', () => {
  for (const result of [
    { category: '建筑垃圾', confidence: 0.9 },
    { key: 'unknown', confidence: 0.9 },
    { key: 'food', category: '可回收物', confidence: 0.9 },
    { key: 'recyclable', confidence: '0.9' },
    { key: 'recyclable', confidence: Number.NaN },
    null
  ]) {
    assert.deepEqual(GarbageAppLogic.normalizeClassification(result), {
      valid: false,
      error: 'INVALID_CLASSIFICATION_RESULT'
    });
  }
});

test('keeps only usable optional service fields', () => {
  assert.deepEqual(
    GarbageAppLogic.normalizeClassification({
      category: '其他垃圾',
      confidence: 0.7,
      label: '  污染纸巾  ',
      bin: 42,
      tip: '',
      steps: ['  擦干  ', '', 5]
    }),
    {
      valid: true,
      error: '',
      confidence: 0.7,
      key: 'residual',
      category: '其他垃圾',
      label: '污染纸巾',
      bin: '',
      tip: '',
      steps: ['擦干']
    }
  );
});

test('classifies high confidence at 0.80 or above', () => {
  assert.equal(GarbageAppLogic.getConfidenceLevel(0.8), 'high');
  assert.equal(GarbageAppLogic.getConfidenceLevel(0.85), 'high');
});

test('classifies medium confidence in [0.60, 0.80)', () => {
  assert.equal(GarbageAppLogic.getConfidenceLevel(0.6), 'medium');
  assert.equal(GarbageAppLogic.getConfidenceLevel(0.79), 'medium');
});

test('classifies confidence below 0.60 as low', () => {
  assert.equal(GarbageAppLogic.getConfidenceLevel(0.59), 'low');
});
