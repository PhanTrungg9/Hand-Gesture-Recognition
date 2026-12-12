const SAMPLE_IMAGE_FILES: Record<string, string> = {
  a: 'a.png',
  b: 'b.png',
  c: 'c.png',
  d: 'd.png',
  đ: 'dd.png',
  e: 'e.png',
  g: 'g.png',
  h: 'h.png',
  i: 'i.png',
  k: 'k.png',
  l: 'l.png',
  m: 'm.png',
  n: 'n.png',
  o: 'o.png',
  p: 'p.png',
  q: 'q.png',
  r: 'r.png',
  s: 's.png',
  t: 't.png',
  u: 'u.png',
  v: 'v.png',
  x: 'x.png',
  y: 'y.png',
  'DẤU MŨ': 'dau-mu.png',
  'DẤU MÓC': 'dau-moc.png',
}

export function sampleImageSrc(label: string): string | null {
  const file = SAMPLE_IMAGE_FILES[label]
  return file ? `${import.meta.env.BASE_URL}samples/${file}` : null
}
