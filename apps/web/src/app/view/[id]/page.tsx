'use client';

import { useParams } from 'next/navigation';
import { useEffect } from 'react';
import { API_URL } from '@/lib/api-client';
import { track } from '@/lib/track';
import styles from './page.module.css';

export default function ViewPage() {
  const params = useParams<{ id: string }>();
  const modelId = params.id;
  const asset = `${API_URL}/storage/${modelId}/${modelId}.splattie`;

  useEffect(() => {
    if (modelId) track('avatar_view', `/view/${modelId}`, { id: modelId });
  }, [modelId]);

  return (
    <main className={styles.page}>
      <iframe
        src={`/editor.html?src=${encodeURIComponent(asset)}`}
        className={styles.editor}
        title="3D asset editor"
      />
    </main>
  );
}
