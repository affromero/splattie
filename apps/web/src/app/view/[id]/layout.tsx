import type { Metadata } from 'next';
import type { ReactNode } from 'react';

// The /view/[id] page is a client component; per-asset metadata lives here.
export async function generateMetadata({
  params,
}: {
  params: Promise<{ id: string }>;
}): Promise<Metadata> {
  const { id } = await params;
  return {
    title: 'Interactive 3D asset · Splattie',
    description: 'An interactive rigged 3D Gaussian asset that reacts to your cursor, made with Splattie.',
    alternates: { canonical: `/view/${id}` },
    // Shared by link only. Any id answers 200, so an index would fill with empty pages.
    robots: { index: false, follow: false },
    openGraph: {
      title: 'Interactive 3D asset · Splattie',
      description: 'Reacts to your cursor. Made with Splattie.',
      url: `/view/${id}`,
    },
  };
}

export default function ViewLayout({ children }: { children: ReactNode }) {
  return children;
}
