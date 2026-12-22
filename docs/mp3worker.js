// MP3 kodlama (lamejs, LGPL) — sayfayı dondurmamak için ayrı işçide.
importScripts('vendor/lame.min.js');
self.onmessage = (e) => {
  const { l, r } = e.data, enc = new lamejs.Mp3Encoder(2, 44100, 192), parts = [], B = 1152 * 20;
  for (let i = 0; i < l.length; i += B) {
    const d = enc.encodeBuffer(l.subarray(i, i + B), r.subarray(i, i + B));
    if (d.length) parts.push(new Uint8Array(d));
    if ((i / B) % 50 === 0) self.postMessage({ p: i / l.length });
  }
  const d = enc.flush(); if (d.length) parts.push(new Uint8Array(d));
  self.postMessage({ blob: new Blob(parts, { type: 'audio/mpeg' }) });
};
