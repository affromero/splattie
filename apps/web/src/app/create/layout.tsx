import type { Metadata } from 'next';
import { notFound } from 'next/navigation';
import type { ReactNode } from 'react';
import { SELF_HOST } from '@/lib/site';

// The /create page is a client component, so its metadata lives in this
// server-component layout segment.
export const metadata: Metadata = {
  title: 'Create your asset · Splattie',
  description:
    'Upload an image and generate an interactive rigged 3D asset that reacts to your visitors. One line of HTML to embed.',
  alternates: { canonical: '/create' },
  robots: { index: SELF_HOST, follow: SELF_HOST },
  openGraph: {
    title: 'Create your asset · Splattie',
    description: 'Turn a portrait, full body, object, or animal image into an interactive 3D asset.',
    url: '/create',
  },
};

export default function CreateLayout({ children }: { children: ReactNode }) {
  // The public build has no generation pipeline, so it must not ask for photos.
  if (!SELF_HOST) notFound();
  return children;
}
