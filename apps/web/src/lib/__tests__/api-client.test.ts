import { afterEach, describe, expect, it, vi } from 'vitest';
import { generateFromUpload, generateHead } from '../api-client';

const PHOTO = new File(['photo'], 'photo.png', { type: 'image/png' });
const ASSET = { modelId: 'm1', splattieUrl: '/storage/m1/m1.splattie' };

function answerWith(body: BodyInit, init?: ResponseInit) {
  vi.stubGlobal('fetch', async () => new Response(body, init));
}

/** Sends the text in pieces, the way a network does. */
function inPieces(text: string, size: number): ReadableStream<Uint8Array> {
  const bytes = new TextEncoder().encode(text);
  return new ReadableStream({
    start(controller) {
      for (let i = 0; i < bytes.length; i += size) controller.enqueue(bytes.slice(i, i + size));
      controller.close();
    },
  });
}

function event(name: string, data: object): string {
  return `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`;
}

afterEach(() => vi.unstubAllGlobals());

describe('generateFromUpload', () => {
  it('shows the reason that the server gives', async () => {
    answerWith(JSON.stringify({ detail: 'Splattie found no face in this photo.' }), { status: 422 });
    await expect(generateFromUpload(PHOTO)).rejects.toThrow('Generation failed. Splattie found no face in this photo.');
  });

  it.each([
    ['a proxy page', '<html>Bad gateway</html>', 502],
    ['a list of invalid fields', JSON.stringify({ detail: [{ loc: ['body', 'image'] }] }), 422],
  ])('shows the status code when the answer is %s', async (_name, body, status) => {
    answerWith(body, { status });
    await expect(generateFromUpload(PHOTO)).rejects.toThrow(`Generation failed. The server answered ${status}.`);
  });
});

describe('generateHead', () => {
  it('reads events that arrive in pieces', async () => {
    const progress = vi.fn();
    answerWith(inPieces(event('progress', { stage: 'generating', pct: 50 }) + event('complete', ASSET), 7));
    await expect(generateHead(PHOTO, PHOTO, progress)).resolves.toEqual(ASSET);
    expect(progress).toHaveBeenCalledWith({ stage: 'generating', pct: 50 });
  });

  it('fails with the reason when the stream ends with an error', async () => {
    const stream = event('progress', { stage: 'loading_model', pct: 10 }) + event('error', { detail: 'No face found.' });
    answerWith(inPieces(stream, 1000));
    await expect(generateHead(PHOTO, PHOTO, () => {})).rejects.toThrow('Generation failed. No face found.');
  });
});
