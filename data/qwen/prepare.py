"""Index raw RGB video on the tested candidate clock; optionally render JPEGs."""
import argparse
import json
import os
from pathlib import Path

import av
from frame_provider import InputRenderer, source_fingerprint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--fps', type=float, default=8)
    p.add_argument('--hand-crop-mode', choices=['legacy'], default='legacy', help='Compatibility identifier; images are RGB only, without crops')
    p.add_argument('--deferred', action='store_true')
    p.add_argument('--decoder-threads', type=int, default=2)
    args = p.parse_args()
    if args.fps <= 0 or args.decoder_threads < 0:
        p.error('--fps must be positive and --decoder-threads nonnegative')
    output = Path(args.output).resolve()
    if args.deferred and output.exists() and any(output.iterdir()):
        p.error('Use a fresh output directory for deferred preparation')
    (output/'frames').mkdir(parents=True, exist_ok=True)
    painter = InputRenderer()
    frames = []
    origin, rate, last_t = decode_pool(args, output, painter, frames)
    if not frames:
        raise ValueError('Empty video')
    manifest = dict(source=str(Path(args.video).resolve()), source_pts_origin_seconds=origin,
                    hand_crop_mode='legacy', duration=last_t+1/rate, sampling_fps=args.fps,
                    physical_overlays=False, frames=frames, index_method='decoded_frames')
    if args.deferred:
        manifest['deferred_images'] = dict(recipe='resized_source_rgb_jpeg90_v1',
            rgb_width=int(os.environ.get('QWEN_RGB_WIDTH','960')),
            rgb_height=int(os.environ.get('QWEN_RGB_HEIGHT','540')),
            hand_crop_mode='legacy', decoder_threads=args.decoder_threads,
            lerobot_root=None, data=None,
            sources=[source_fingerprint(args.video),
                     source_fingerprint(Path(__file__).with_name('frame_provider.py'))])
    (output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print('Prepared', len(frames), 'frames in', output, flush=True)


def decode_pool(args, output, painter, frames):
    next_t, origin, rate, last_t = 0., None, None, 0.
    with av.open(args.video) as container:
        stream = container.streams.video[0]
        if args.decoder_threads:
            stream.thread_type = 'AUTO'
            stream.codec_context.thread_count = args.decoder_threads
        if stream.average_rate is None or float(stream.average_rate) <= 0:
            raise ValueError('Cannot determine video frame rate; prepare a timestamped manifest explicitly')
        rate = float(stream.average_rate)
        for i, frame in enumerate(container.decode(stream)):
            source_t = float(frame.pts*frame.time_base)
            if origin is None:
                origin = source_t
            t = source_t-origin
            last_t = t
            if t+1e-8 < next_t:
                continue
            next_t += 1/args.fps
            path = output/'frames'/f'{i:08d}.jpg'
            if not args.deferred:
                image = painter.draw(frame.to_image().convert('RGB'), i, t)
                image.save(path, quality=90)
            frames.append({'frame_index': i, 'time': t, 'path': str(path)})
    return origin, rate, last_t


if __name__ == '__main__':
    main()
