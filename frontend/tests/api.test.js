import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { api } from '../src/services/api.js';

describe('analysis API client', () => {
  let storage;

  beforeEach(() => {
    storage = new Map();
    vi.stubGlobal('localStorage', {
      getItem: vi.fn((key) => storage.get(key) ?? null),
      removeItem: vi.fn((key) => storage.delete(key)),
    });
    vi.stubGlobal('window', { dispatchEvent: vi.fn() });
    vi.stubGlobal('fetch', vi.fn());
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('sends authenticated analysis input and returns structured transformer results', async () => {
    const payload = {
      text: 'I feel joyful and grateful.',
      consent: true,
    };
    const responseData = {
      id: 17,
      sentiment: 'positive',
      compound_score: 0.81,
      analysis_metadata: {
        transformer: {
          available: true,
          predictions: [{ emotion: 'joy', confidence: 0.91 }],
        },
      },
    };
    storage.set('emosense_token', 'test-token');
    fetch.mockResolvedValue({
      status: 201,
      ok: true,
      json: vi.fn().mockResolvedValue(responseData),
    });

    const result = await api.analyze(payload);

    expect(fetch).toHaveBeenCalledTimes(1);
    const [url, options] = fetch.mock.calls[0];
    expect(url).toMatch(/\/analyze$/);
    expect(options.method).toBe('POST');
    expect(options.headers.Authorization).toBeTruthy();
    expect(JSON.parse(options.body)).toEqual(payload);
    expect(result).toEqual(responseData);
  });

  it('does not send analysis input without explicit consent', async () => {
    await expect(api.analyze({ text: 'A private reflection.', consent: false }))
      .rejects.toThrow('Please provide your consent before analyzing your text.');

    expect(fetch).not.toHaveBeenCalled();
  });

  it('clears saved auth and dispatches the unauthorized event after a 401', async () => {
    storage.set('emosense_token', 'expired-token');
    storage.set('emosense_user', '{"id":17}');
    fetch.mockResolvedValue({
      status: 401,
      ok: false,
      json: vi.fn().mockResolvedValue({ detail: 'Session token has expired.' }),
    });

    await expect(api.getMe()).rejects.toThrow('Session token has expired.');

    expect(localStorage.removeItem).toHaveBeenNthCalledWith(1, 'emosense_token');
    expect(localStorage.removeItem).toHaveBeenNthCalledWith(2, 'emosense_user');
    expect(window.dispatchEvent).toHaveBeenCalledTimes(1);
  });
});
