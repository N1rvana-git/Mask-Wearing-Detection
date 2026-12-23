/**
 * Entry dispatcher.
 *
 * The Phase 3 harness must stay reproducible by the untouched
 * `scripts/run-harness.mjs`, which opens `/?autorun=1`. So the app page keeps a
 * harness mode: `?autorun=1` (what the runner uses), `?mode=harness`, or the
 * dedicated `/harness.html` entry. Everything else boots the Phase 4 UI.
 *
 * The harness module is dynamically imported so the interaction bundle does not
 * pull it in, and vice versa.
 */
const params = new URLSearchParams(window.location.search);
const wantsHarness = params.get('mode') === 'harness' || params.get('autorun') === '1';

if (wantsHarness) {
  // `harness.ts` wires itself to #status/#log/#run when present and otherwise
  // logs to the console only; it always exposes `window.__HARNESS_RESULT__`.
  void import('./harness');
} else {
  void import('./app/main');
}
