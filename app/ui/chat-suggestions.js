(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.ChatSuggestions = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  const COMMON_RAG_QUESTIONS = [
    'Summarize the active knowledge base',
    'What are the key findings?',
    'What are the main risks?',
    'Compare the most relevant documents',
    'List the most important dates',
    'Extract the action items',
    'What are the compliance requirements?',
    'Explain the answer in simple terms',
  ];

  const SPELLING_CORRECTIONS = {
    teh: 'the',
    summry: 'summary',
    sumary: 'summary',
    documant: 'document',
    documnet: 'document',
    knowladge: 'knowledge',
    retrival: 'retrieval',
    relevent: 'relevant',
    comapre: 'compare',
    anlysis: 'analysis',
    qustion: 'question',
    infromation: 'information',
    definaton: 'definition',
    reccomend: 'recommend',
    writting: 'writing',
  };

  function normalizeForMatch(value) {
    return String(value ?? '')
      .toLocaleLowerCase()
      .replace(/[^\p{L}\p{N}]+/gu, ' ')
      .trim()
      .replace(/\s+/g, ' ');
  }

  function prefixMatch(query, candidate) {
    const normalizedQuery = normalizeForMatch(query);
    if (!normalizedQuery) return false;
    return normalizeForMatch(candidate).startsWith(normalizedQuery);
  }

  function editDistance(leftValue, rightValue) {
    const left = Array.from(String(leftValue ?? '').toLocaleLowerCase());
    const right = Array.from(String(rightValue ?? '').toLocaleLowerCase());
    const previous = Array.from({ length: right.length + 1 }, (_, index) => index);
    for (let leftIndex = 1; leftIndex <= left.length; leftIndex += 1) {
      const current = [leftIndex];
      for (let rightIndex = 1; rightIndex <= right.length; rightIndex += 1) {
        const substitution = previous[rightIndex - 1] + (left[leftIndex - 1] === right[rightIndex - 1] ? 0 : 1);
        current[rightIndex] = Math.min(
          current[rightIndex - 1] + 1,
          previous[rightIndex] + 1,
          substitution,
        );
      }
      previous.splice(0, previous.length, ...current);
    }
    return previous[right.length];
  }

  function preserveCase(original, replacement) {
    if (original === original.toUpperCase()) return replacement.toUpperCase();
    if (original[0] === original[0].toUpperCase()) {
      return replacement[0].toUpperCase() + replacement.slice(1);
    }
    return replacement;
  }

  function correctSpelling(value) {
    return String(value ?? '').replace(/[A-Za-z]+/g, token => {
      const normalizedToken = token.toLocaleLowerCase();
      const correction = Object.hasOwn(SPELLING_CORRECTIONS, normalizedToken)
        ? SPELLING_CORRECTIONS[normalizedToken]
        : undefined;
      return correction ? preserveCase(token, correction) : token;
    });
  }

  function sanitizeHistory(history) {
    if (!Array.isArray(history)) return [];
    return history
      .map(turn => {
        if (typeof turn === 'string') return turn.trim();
        if (turn && turn.role === 'user' && typeof turn.content === 'string') return turn.content.trim();
        return '';
      })
      .filter(Boolean)
      .slice(-40);
  }

  function sanitizeDocumentNames(documentNames) {
    if (!Array.isArray(documentNames)) return [];
    return documentNames
      .map(name => typeof name === 'string' ? name.trim() : '')
      .filter(Boolean)
      .slice(0, 100);
  }

  function createContextStore() {
    let current = { scopeKey: '', documentNames: [], history: [] };
    return {
      setContext(context = {}) {
        current = {
          scopeKey: typeof context.scopeKey === 'string' ? context.scopeKey : '',
          documentNames: sanitizeDocumentNames(context.documentNames),
          history: sanitizeHistory(context.history),
        };
        return this.getContext();
      },
      getContext() {
        return {
          scopeKey: current.scopeKey,
          documentNames: [...current.documentNames],
          history: [...current.history],
        };
      },
      addHistory(value) {
        const text = typeof value === 'string' ? value.trim() : '';
        if (text) current.history = [...current.history, text].slice(-40);
        return this.getContext();
      },
      clear() {
        current = { scopeKey: '', documentNames: [], history: [] };
      },
    };
  }

  function buildCandidates(context = {}) {
    const candidates = [];
    const add = (text, source, recency = 0) => {
      const clean = typeof text === 'string' ? text.trim() : '';
      if (clean) candidates.push({ text: clean, source, recency });
    };

    for (const question of COMMON_RAG_QUESTIONS) add(question, 'common');
    for (const name of sanitizeDocumentNames(context.documentNames)) {
      add(`Summarize ${name}`, 'document');
      add(`What does ${name} contain?`, 'document');
      add(`What are the key points in ${name}?`, 'document');
    }
    const history = sanitizeHistory(context.history);
    history.forEach((query, index) => add(query, 'history', index + 1));
    return candidates;
  }

  function scoreCandidate(query, candidate) {
    const normalizedQuery = normalizeForMatch(query);
    const normalizedCandidate = normalizeForMatch(candidate.text);
    if (!normalizedQuery || !normalizedCandidate) return -1;
    if (normalizedCandidate.startsWith(normalizedQuery)) return 1000;

    if (normalizedQuery.length < 4) return -1;
    const prefixLength = Math.min(normalizedQuery.length, normalizedCandidate.length);
    const distance = editDistance(normalizedQuery, normalizedCandidate.slice(0, prefixLength));
    const tolerance = Math.max(2, Math.floor(normalizedQuery.length / 3));
    if (distance <= tolerance) return 600 - distance * 50;
    return -1;
  }

  function rankSuggestions(query, context = {}, limit = 4) {
    const normalizedQuery = normalizeForMatch(query);
    if (normalizedQuery.length < 2) return [];
    const max = Math.max(0, Math.min(4, Number(limit) || 4));
    if (!max) return [];

    const ranked = [];
    const seen = new Set();
    const add = (text, source, score) => {
      const key = normalizeForMatch(text);
      if (!key || seen.has(key)) return;
      seen.add(key);
      ranked.push({ text, source, score });
    };

    const corrected = correctSpelling(String(query ?? '').trim());
    if (corrected && normalizeForMatch(corrected) !== normalizedQuery) {
      add(corrected, 'spelling', 1200);
    }

    const historyLength = sanitizeHistory(context.history).length;
    for (const candidate of buildCandidates(context)) {
      const score = scoreCandidate(normalizedQuery, candidate);
      if (score < 0) continue;
      const sourceWeight = candidate.source === 'history'
        ? 40 + candidate.recency / Math.max(1, historyLength)
        : candidate.source === 'document' ? 20 : 10;
      add(candidate.text, candidate.source, score + sourceWeight);
    }
    ranked.sort((left, right) => right.score - left.score || left.text.localeCompare(right.text));
    return ranked.slice(0, max).map(({ text, source }) => ({ text, source }));
  }

  function keyboardAction({
    key,
    shiftKey = false,
    isComposing = false,
    suggestionCount = 0,
    selectedIndex = -1,
  }) {
    if (key === 'ArrowDown' && suggestionCount > 0) return { type: 'move', delta: 1 };
    if (key === 'ArrowUp' && suggestionCount > 0) return { type: 'move', delta: -1 };
    if (key === 'Tab' && suggestionCount > 0 && selectedIndex >= 0) return { type: 'accept' };
    if (key === 'Escape' && suggestionCount > 0) return { type: 'dismiss' };
    if (key === 'Enter' && !shiftKey && !isComposing) return { type: 'send' };
    return { type: 'none' };
  }

  function mount({ input, list, onSend }) {
    if (!input || !list) throw new Error('Chat suggestions require an input and suggestion list.');
    const contextStore = createContextStore();
    let suggestions = [];
    let selectedIndex = -1;

    input.setAttribute('aria-autocomplete', 'list');
    input.setAttribute('aria-controls', list.id);
    input.setAttribute('aria-expanded', 'false');

    function setExpanded(expanded) {
      list.hidden = !expanded;
      input.setAttribute('aria-expanded', String(expanded));
      if (!expanded) input.removeAttribute('aria-activedescendant');
    }

    function updateSelection() {
      const options = list.querySelectorAll('[data-suggestion-index]');
      options.forEach((option, index) => {
        const selected = index === selectedIndex;
        option.setAttribute('aria-selected', String(selected));
        if (selected) input.setAttribute('aria-activedescendant', option.id);
      });
    }

    function render() {
      list.replaceChildren();
      suggestions.forEach((suggestion, index) => {
        const option = document.createElement('button');
        option.type = 'button';
        option.id = `${list.id}-option-${index}`;
        option.className = 'chat-suggestion';
        option.dataset.suggestionIndex = String(index);
        option.setAttribute('role', 'option');
        option.setAttribute('aria-selected', 'false');
        option.textContent = suggestion.text;
        list.append(option);
      });
      setExpanded(suggestions.length > 0);
      updateSelection();
    }

    function update() {
      suggestions = rankSuggestions(input.value, contextStore.getContext(), 4);
      selectedIndex = suggestions.length ? 0 : -1;
      render();
    }

    function accept(index = selectedIndex) {
      const suggestion = suggestions[index];
      if (!suggestion) return;
      input.value = suggestion.text;
      input.focus();
      input.setSelectionRange(input.value.length, input.value.length);
      suggestions = [];
      selectedIndex = -1;
      render();
    }

    function move(delta) {
      if (!suggestions.length) return;
      selectedIndex = (selectedIndex + delta + suggestions.length) % suggestions.length;
      updateSelection();
    }

    function onKeydown(event) {
      const action = keyboardAction({
        key: event.key,
        shiftKey: event.shiftKey,
        isComposing: event.isComposing,
        suggestionCount: suggestions.length,
        selectedIndex,
      });
      if (action.type === 'move') {
        event.preventDefault();
        move(action.delta);
      } else if (action.type === 'accept') {
        event.preventDefault();
        accept();
      } else if (action.type === 'dismiss') {
        event.preventDefault();
        suggestions = [];
        selectedIndex = -1;
        render();
      } else if (action.type === 'send') {
        event.preventDefault();
        if (typeof onSend === 'function') onSend();
      }
    }

    function onListPointerDown(event) {
      event.preventDefault();
    }

    function onListClick(event) {
      const option = event.target.closest('[data-suggestion-index]');
      if (!option) return;
      accept(Number(option.dataset.suggestionIndex));
    }

    function onBlur() {
      setTimeout(() => {
        suggestions = [];
        selectedIndex = -1;
        render();
      }, 0);
    }

    input.addEventListener('input', update);
    input.addEventListener('keydown', onKeydown);
    input.addEventListener('blur', onBlur);
    list.addEventListener('pointerdown', onListPointerDown);
    list.addEventListener('mousedown', onListPointerDown);
    list.addEventListener('click', onListClick);

    return {
      setContext(context) {
        contextStore.setContext(context);
        suggestions = [];
        selectedIndex = -1;
        render();
      },
      addHistory(value) {
        contextStore.addHistory(value);
        suggestions = [];
        selectedIndex = -1;
        render();
      },
      dismiss() {
        suggestions = [];
        selectedIndex = -1;
        render();
      },
      update,
      destroy() {
        input.removeEventListener('input', update);
        input.removeEventListener('keydown', onKeydown);
        input.removeEventListener('blur', onBlur);
        list.removeEventListener('pointerdown', onListPointerDown);
        list.removeEventListener('mousedown', onListPointerDown);
        list.removeEventListener('click', onListClick);
        input.removeAttribute('aria-autocomplete');
        input.removeAttribute('aria-controls');
        input.removeAttribute('aria-expanded');
        input.removeAttribute('aria-activedescendant');
      },
    };
  }

  return {
    COMMON_RAG_QUESTIONS,
    buildCandidates,
    correctSpelling,
    createContextStore,
    editDistance,
    keyboardAction,
    mount,
    prefixMatch,
    rankSuggestions,
  };
});
