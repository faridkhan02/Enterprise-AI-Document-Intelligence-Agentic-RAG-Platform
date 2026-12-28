const test = require('node:test');
const assert = require('node:assert/strict');
const {
  buildCandidates,
  correctSpelling,
  createContextStore,
  keyboardAction,
  prefixMatch,
  rankSuggestions,
} = require('../../app/ui/chat-suggestions.js');

test('prefix matching supports RAG question autocomplete', () => {
  assert.equal(prefixMatch('summar', 'Summarize the active knowledge base'), true);
  const suggestions = rankSuggestions('summar', {
    documentNames: ['RBI Annual Report'],
    history: [],
  });
  assert.ok(suggestions.length > 0);
  assert.ok(suggestions.length <= 4);
  assert.ok(suggestions.some(({ text }) => text.startsWith('Summarize')));
});

test('typo correction suggests a corrected query without mutating the input', () => {
  const original = 'What is the summry';
  assert.equal(correctSpelling(original), 'What is the summary');
  assert.equal(original, 'What is the summry');
  assert.ok(rankSuggestions(original, {}, 4).some(({ source }) => source === 'spelling'));
});

test('spelling correction ignores inherited Object properties', () => {
  assert.equal(correctSpelling('constructor'), 'constructor');
  assert.equal(correctSpelling('CONSTRUCTOR'), 'CONSTRUCTOR');
});

test('short queries use exact prefix matching only', () => {
  const suggestions = rankSuggestions('hi', {
    documentNames: ['RBI Annual Report'],
    history: [],
  });
  assert.deepEqual(suggestions, []);
});

test('unrelated queries and technical terms remain unchanged', () => {
  assert.equal(correctSpelling('OpenAI RAGAS Cohere'), 'OpenAI RAGAS Cohere');
  assert.equal(correctSpelling('xyzzy unknownterm'), 'xyzzy unknownterm');
  assert.deepEqual(rankSuggestions('xyzzy', {
    documentNames: ['RBI Annual Report'],
    history: ['Previous conversation'],
  }), []);
});

test('keyboard actions support navigation, acceptance, dismissal, and sending', () => {
  assert.deepEqual(
    keyboardAction({ key: 'ArrowDown', suggestionCount: 4, selectedIndex: -1 }),
    { type: 'move', delta: 1 },
  );
  assert.deepEqual(
    keyboardAction({ key: 'ArrowUp', suggestionCount: 4, selectedIndex: 2 }),
    { type: 'move', delta: -1 },
  );
  assert.deepEqual(
    keyboardAction({ key: 'Tab', suggestionCount: 4, selectedIndex: 0 }),
    { type: 'accept' },
  );
  assert.deepEqual(
    keyboardAction({ key: 'Escape', suggestionCount: 4, selectedIndex: 0 }),
    { type: 'dismiss' },
  );
  assert.deepEqual(
    keyboardAction({ key: 'Enter', shiftKey: false, isComposing: false }),
    { type: 'send' },
  );
  assert.deepEqual(
    keyboardAction({ key: 'Enter', shiftKey: true, isComposing: false }),
    { type: 'none' },
  );
});

test('context store replaces prior conversation and knowledge-base context', () => {
  const store = createContextStore();
  store.setContext({
    scopeKey: 'session-a:conversation-a',
    documentNames: ['Private report.pdf'],
    history: ['Private query'],
  });
  store.setContext({
    scopeKey: 'session-b:conversation-b',
    documentNames: ['Public report.pdf'],
    history: ['Public query'],
  });

  const context = store.getContext();
  assert.deepEqual(context.documentNames, ['Public report.pdf']);
  assert.deepEqual(context.history, ['Public query']);
  const candidates = buildCandidates(context).map(candidate => candidate.text).join('\n');
  assert.doesNotMatch(candidates, /Private/);
  assert.equal(rankSuggestions('Private', context).length, 0);
});
