(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.GarbageAppLogic = factory();
  }
})(typeof window !== 'undefined' ? window : this, function () {
  var MAX_IMAGE_SIZE = 10 * 1024 * 1024;
  var IMAGE_TYPES = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp'];
  var CATEGORY_DEFINITIONS = [
    { key: 'recyclable', category: '可回收物' },
    { key: 'hazardous', category: '有害垃圾' },
    { key: 'food', category: '厨余垃圾' },
    { key: 'residual', category: '其他垃圾' }
  ];

  function validateImage(file) {
    var type = file && typeof file.type === 'string' ? file.type.toLowerCase() : '';

    if (IMAGE_TYPES.indexOf(type) === -1) {
      return { valid: false, message: '请选择 JPG、PNG 或 WEBP 图片' };
    }

    if (file.size > MAX_IMAGE_SIZE) {
      return { valid: false, message: '图片大小不能超过 10MB' };
    }

    return { valid: true, message: '' };
  }

  function clampConfidence(confidence) {
    if (typeof confidence !== 'number' || !isFinite(confidence)) {
      return 0;
    }
    return Math.max(0, Math.min(1, confidence));
  }

  function findCategory(value) {
    if (typeof value !== 'string' || !value.trim()) return null;
    var normalized = value.trim().toLowerCase();
    return CATEGORY_DEFINITIONS.find(function (definition) {
      return definition.key === normalized || definition.category === value.trim();
    }) || null;
  }

  function optionalString(value) {
    return typeof value === 'string' ? value.trim() : '';
  }

  function invalidClassification() {
    return { valid: false, error: 'INVALID_CLASSIFICATION_RESULT' };
  }

  function normalizeClassification(result) {
    if (!result || typeof result !== 'object') return invalidClassification();
    if (typeof result.confidence !== 'number' || !isFinite(result.confidence)) {
      return invalidClassification();
    }

    var keyDefinition = result.key == null || result.key === '' ? null : findCategory(result.key);
    var categoryDefinition = result.category == null || result.category === '' ? null : findCategory(result.category);
    if ((result.key && !keyDefinition) || (result.category && !categoryDefinition)) {
      return invalidClassification();
    }

    var definition = keyDefinition || categoryDefinition;
    if (!definition || (keyDefinition && categoryDefinition && keyDefinition.key !== categoryDefinition.key)) {
      return invalidClassification();
    }

    return {
      valid: true,
      error: '',
      confidence: clampConfidence(result.confidence),
      key: definition.key,
      category: definition.category,
      label: optionalString(result.label),
      bin: optionalString(result.bin),
      tip: optionalString(result.tip),
      steps: Array.isArray(result.steps)
        ? result.steps.map(optionalString).filter(Boolean)
        : []
    };
  }

  function getConfidenceLevel(confidence) {
    confidence = clampConfidence(confidence);
    if (confidence >= 0.8) return 'high';
    if (confidence >= 0.6) return 'medium';
    return 'low';
  }

  return {
    validateImage: validateImage,
    normalizeClassification: normalizeClassification,
    getConfidenceLevel: getConfidenceLevel
  };
});
