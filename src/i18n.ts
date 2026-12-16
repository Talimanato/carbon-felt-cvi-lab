import { en, type MessageKey } from './locales/en.ts';
import { zhCN } from './locales/zh-CN.ts';

export type Locale = 'en' | 'zh-CN';
export type { MessageKey };
export const LOCALE_STORAGE_KEY = 'cvi-lab-locale';

const DICTIONARIES: Record<Locale, Record<MessageKey, string>> = {
  en,
  'zh-CN': zhCN,
};

let currentLocale: Locale | null = null;
const listeners = new Set<(locale: Locale) => void>();

export function normalizeLocale(raw: string | null | undefined): Locale | null {
  if (!raw) return null;
  const s = raw.trim().toLowerCase().replace(/_/g, '-');
  if (s === 'zh' || s === 'zh-cn' || s === 'zh-hans' || s.startsWith('zh-')) return 'zh-CN';
  if (s === 'en' || s.startsWith('en-')) return 'en';
  return null;
}

function isBrowserDom(): boolean {
  return typeof window !== 'undefined' && typeof document !== 'undefined';
}

export function detectInitialLocale(): Locale {
  if (!isBrowserDom()) return 'en';

  // 1. URL query override (?lang=en | ?lang=zh-CN) — per-session, does NOT clobber localStorage
  try {
    const param = new URLSearchParams(window.location.search).get('lang');
    const fromUrl = normalizeLocale(param);
    if (fromUrl) return fromUrl;
  } catch { /* ignore invalid URL in restricted environments */ }

  // 2. Saved explicit preference
  try {
    const saved = normalizeLocale(window.localStorage.getItem(LOCALE_STORAGE_KEY));
    if (saved) return saved;
  } catch { /* storage disabled or blocked */ }

  // 3. Browser language auto-detection
  try {
    const nav = window.navigator ?? globalThis.navigator;
    const langs = Array.isArray(nav?.languages) && nav.languages.length
      ? nav.languages
      : nav?.language
        ? [nav.language]
        : [];
    for (const lang of langs) {
      const matched = normalizeLocale(lang);
      if (matched) return matched;
    }
  } catch { /* ignore */ }

  // 4. Universal fallback
  return 'en';
}

function syncDocumentMeta(locale: Locale): void {
  if (!isBrowserDom()) return;
  try {
    document.documentElement.lang = locale;
    document.title = t('app.title');
    const desc = document.querySelector<HTMLMetaElement>('meta[name="description"]');
    if (desc) desc.content = t('app.description');
  } catch { /* ignore in synthetic DOM environments */ }
}

export function initLocale(): Locale {
  const detected = detectInitialLocale();
  currentLocale = detected;
  syncDocumentMeta(detected);
  return detected;
}

export function getLocale(): Locale {
  if (currentLocale === null) {
    currentLocale = detectInitialLocale();
  }
  return currentLocale;
}

export function setLocale(
  next: Locale,
  opts?: { persist?: boolean; syncUrl?: boolean },
): void {
  const resolved = normalizeLocale(next) ?? 'en';
  const previous = currentLocale;
  currentLocale = resolved;

  if (isBrowserDom()) {
    if (opts?.persist) {
      try {
        window.localStorage.setItem(LOCALE_STORAGE_KEY, resolved);
      } catch { /* storage disabled or blocked */ }
    }
    if (opts?.syncUrl) {
      try {
        const url = new URL(window.location.href);
        if (url.searchParams.has('lang')) {
          url.searchParams.delete('lang');
          window.history.replaceState({}, '', url.pathname + url.search + url.hash);
        }
      } catch { /* file:// or restricted history */ }
    }
    syncDocumentMeta(resolved);
  }

  if (previous !== resolved) {
    for (const listener of listeners) {
      listener(resolved);
    }
  }
}

export function withLocale<T>(locale: Locale, fn: () => T): T {
  const previous = currentLocale;
  currentLocale = normalizeLocale(locale) ?? 'en';
  try {
    return fn();
  } finally {
    currentLocale = previous;
  }
}

export function onLocaleChange(listener: (locale: Locale) => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function tFor(locale: Locale, key: MessageKey, params?: Record<string, string | number>): string {
  const dict = DICTIONARIES[normalizeLocale(locale) ?? 'en'];
  const template = dict[key] ?? en[key];
  if (!params) return template;
  return template.replace(/\{(\w+)\}/g, (_, k: string) => (params[k] !== undefined ? String(params[k]) : ''));
}

export function t(key: MessageKey, params?: Record<string, string | number>): string {
  return tFor(getLocale(), key, params);
}

export function applyStaticLocale(root?: ParentNode): void {
  const target: ParentNode | null = root ?? (typeof document !== 'undefined' ? document : null);
  if (!target) return;

  target.querySelectorAll<HTMLElement>('[data-i18n]').forEach(el => {
    const key = el.getAttribute('data-i18n') as MessageKey | null;
    if (key) el.textContent = t(key);
  });
  target.querySelectorAll<HTMLElement>('[data-i18n-html]').forEach(el => {
    const key = el.getAttribute('data-i18n-html') as MessageKey | null;
    if (key) el.innerHTML = t(key);
  });
  target.querySelectorAll<HTMLElement>('[data-i18n-title]').forEach(el => {
    const key = el.getAttribute('data-i18n-title') as MessageKey | null;
    if (key) el.setAttribute('title', t(key));
  });
  target.querySelectorAll<HTMLElement>('[data-i18n-aria]').forEach(el => {
    const key = el.getAttribute('data-i18n-aria') as MessageKey | null;
    if (key) el.setAttribute('aria-label', t(key));
  });
  target.querySelectorAll<HTMLElement>('[data-i18n-placeholder]').forEach(el => {
    const key = el.getAttribute('data-i18n-placeholder') as MessageKey | null;
    if (key) el.setAttribute('placeholder', t(key));
  });
}

// Display-only translator for canonical built-in preset sensor IDs while keeping
// internal SensorPoint.label / spatialSelection.id invariant across locale switches.
export function formatSensorLabel(rawLabel: string): string {
  if (getLocale() === 'zh-CN') return rawLabel;
  let match = /^壁面(\d+)$/.exec(rawLabel);
  if (match) return `Wall ${match[1]}`;
  match = /^装填(\d+)$/.exec(rawLabel);
  if (match) return `Load ${match[1]}`;
  match = /^自定义(\d+)$/.exec(rawLabel);
  if (match) return `Custom ${match[1]}`;
  return rawLabel;
}
