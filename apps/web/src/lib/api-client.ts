import type {
  AssetType,
  GenerationProgress,
  GenerationResult,
  HealthResponse,
  ReconstructBackend,
  SegmentResponse,
} from '@/types/api';

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8000';

export { API_URL };

/** Uses the reason that the server gives. HTTP/2 has no status text, so the code has to do when there is none. */
async function failure(action: string, res: Response): Promise<Error> {
  const body = (await res.json().catch(() => null)) as { detail?: unknown } | null;
  const reason = typeof body?.detail === 'string' ? body.detail : `The server answered ${res.status}.`;
  return new Error(`${action} failed. ${reason}`);
}

export async function segmentImage(image: File): Promise<SegmentResponse> {
  const formData = new FormData();
  formData.append('image', image);

  const res = await fetch(`${API_URL}/segment`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    throw await failure('Segmentation', res);
  }

  return res.json();
}

export async function generateFromUpload(
  image: File,
  assetType: AssetType = 'head',
  backend?: ReconstructBackend
): Promise<GenerationResult & { inferenceSeconds: number }> {
  const formData = new FormData();
  formData.append('image', image);

  // Select by category, not method — the backend resolves head/body/object to
  // the registered generation method. `backend` optionally picks the quadruped
  // reconstruction model (TripoSplat/TRELLIS); other categories ignore it.
  const params = new URLSearchParams({ assetType });
  if (backend) params.set('backend', backend);
  const res = await fetch(`${API_URL}/generate-from-upload?${params}`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    throw await failure('Generation', res);
  }

  return res.json();
}

export async function generateHead(
  image: File,
  mask: Blob,
  onProgress: (progress: GenerationProgress) => void
): Promise<GenerationResult> {
  const formData = new FormData();
  formData.append('image', image);
  formData.append('mask', mask, 'mask.png');

  const res = await fetch(`${API_URL}/generate`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    throw await failure('Generation', res);
  }

  const reader = res.body?.getReader();
  if (!reader) throw new Error('No response body');

  const decoder = new TextDecoder();
  let unfinishedLine = '';
  let result: GenerationResult | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    const lines = (unfinishedLine + decoder.decode(value, { stream: true })).split('\n');
    unfinishedLine = lines.pop() ?? '';
    for (const line of lines) {
      if (!line.startsWith('data: ')) continue;
      const data = JSON.parse(line.slice(6));

      if ('pct' in data) {
        onProgress(data as GenerationProgress);
      } else if ('modelId' in data) {
        result = data as GenerationResult;
      } else if ('detail' in data) {
        throw new Error(`Generation failed. ${data.detail}`);
      }
    }
  }

  if (!result) throw new Error('No generation result received');
  return result;
}

export async function checkHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_URL}/health`);
  return res.json();
}
