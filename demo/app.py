"""Web demo for the CLIP ViT-B/32 probes; also usable from the terminal.

    python demo/app.py                       # open the web demo at http://127.0.0.1:7860
    python demo/app.py classify image.jpg cat dog "red car"
    python demo/app.py spatial --count 5
"""
import argparse
import base64
import io
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_CONFIG = ROOT / 'configs/clip_b32_cifar100.json'
SET_B = ROOT / 'results/natural_confirmation_selection_v1/selected.json'
PAGE = Path(__file__).with_name('index.html')
RELATIONS = ('left', 'right')
LOCK = threading.Lock()


class Demo:
    def __init__(self, device):
        import torch
        from vlm_probe.model_adapters import load_model
        if device == 'cuda' and not torch.cuda.is_available():
            device = 'cpu'
        self.device = device
        self.model = load_model(ROOT, json.loads(MODEL_CONFIG.read_text(encoding='utf-8')), device)
        self.examples = [r for r in json.loads(SET_B.read_text(encoding='utf-8')) if r['target'] in (0, 1)]

    def texts(self, texts):
        import torch
        with torch.inference_mode():
            x = self.model.encode_texts(texts).float()
        return x / x.norm(dim=-1, keepdim=True)

    def images(self, images):
        import torch
        batch = torch.stack([self.model.preprocess(im) for im in images]).to(self.device)
        with torch.inference_mode():
            x = self.model.encode_images(batch).float()
        return x / x.norm(dim=-1, keepdim=True)

    def classify(self, image, labels, template='a photo of a {}.'):
        prompts = [template.format(label) for label in labels]
        with LOCK:
            sims = (self.images([image]) @ self.texts(prompts).T)[0]
        probs = (100 * sims).softmax(dim=-1).cpu().tolist()
        rows = [{'label': l, 'prompt': p, 'probability': pr, 'cosine': float(s)}
                for l, p, pr, s in zip(labels, prompts, probs, sims.cpu().tolist())]
        return sorted(rows, key=lambda r: -r['probability'])

    def spatial(self, image, object_a, object_b, target=None):
        from PIL import ImageOps
        from vlm_probe.depth.natural import article
        from vlm_probe.spatial_diagnostics.natural_regions import baseline_canvas
        from vlm_probe.spatial_diagnostics.quadrant_mitigation import crop_half_canvases
        a, b = article(object_a), article(object_b)
        captions = [f'an image of {a} to the {rel} of {b}.' for rel in RELATIONS]
        objects = [f'a photo of {a}.', f'a photo of {b}.']
        views = []
        for name, view, truth in [('original', image, target),
                                  ('mirror', ImageOps.mirror(image), None if target is None else 1 - target)]:
            canvas = baseline_canvas(view)
            halves = crop_half_canvases(canvas)
            with LOCK:
                feats = self.images([canvas, halves['left'], halves['right']])
                rel, obj = self.texts(captions), self.texts(objects)
            whole = (100 * feats[0] @ rel.T).softmax(dim=-1).cpu().tolist()
            s = (feats[1:] @ obj.T).cpu().tolist()
            h = (s[0][0] - s[1][0]) - (s[0][1] - s[1][1])
            views.append({
                'view': name, 'image': png(canvas), 'truth': None if truth is None else RELATIONS[truth],
                'captions': captions, 'whole_probabilities': whole,
                'whole_answer': RELATIONS[int(whole[1] > whole[0])],
                'region_scores': {'left_a': s[0][0], 'left_b': s[0][1], 'right_a': s[1][0], 'right_b': s[1][1]},
                'h': h, 'region_answer': RELATIONS[0 if h > 0 else 1]})
        return {'object_a': object_a, 'object_b': object_b, 'views': views,
                'whole_flips': views[0]['whole_answer'] != views[1]['whole_answer'],
                'region_flips': views[0]['region_answer'] != views[1]['region_answer']}

    def example(self, index):
        from PIL import Image
        from vlm_probe.depth.natural import download_image
        row = download_image(self.examples[index])
        with Image.open(ROOT / row['image_path']) as im:
            return im.convert('RGB'), row


def png(image, split=False, size=None):
    from PIL import ImageDraw
    image = image.copy()
    if size:
        image.thumbnail((size, size))
    if split:
        draw = ImageDraw.Draw(image)
        x = image.width // 2
        draw.line([(x, 0), (x, image.height)], fill=(255, 255, 255), width=2)
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


def decode(data_url):
    from PIL import Image
    raw = base64.b64decode(data_url.split(',', 1)[1])
    return Image.open(io.BytesIO(raw)).convert('RGB')


def serve(demo, host, port, open_browser):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, payload, status=200, kind='application/json'):
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path in ('/', '/index.html'):
                return self.reply(PAGE.read_bytes(), kind='text/html; charset=utf-8')
            if url.path == '/api/examples':
                return self.reply([{'index': i, 'id': r['source_image_id'], 'a': r['category_a'], 'b': r['category_b'],
                                    'truth': RELATIONS[r['target']]} for i, r in enumerate(demo.examples)])
            if url.path.startswith('/api/thumb/'):
                try:
                    image, _ = demo.example(int(url.path.rsplit('/', 1)[1]))
                except Exception as exc:
                    return self.reply({'error': str(exc)}, 400)
                full = parse_qs(url.query).get('full') == ['1']
                return self.reply({'image': png(image, size=None if full else 160)})
            self.reply({'error': 'not found'}, 404)

        def do_POST(self):
            try:
                data = json.loads(self.rfile.read(int(self.headers['Content-Length'])) or b'{}')
                if self.path == '/api/classify':
                    labels = [l.strip() for l in data['labels'] if l.strip()]
                    if not labels:
                        raise ValueError('Enter at least one label.')
                    return self.reply({'results': demo.classify(decode(data['image']), labels,
                                                                data.get('template') or 'a photo of a {}.')})
                if self.path == '/api/spatial':
                    if 'example' in data:
                        image, row = demo.example(int(data['example']))
                        result = demo.spatial(image, row['category_a'], row['category_b'], row['target'])
                        result['source_image_id'] = row['source_image_id']
                    else:
                        if not data.get('a') or not data.get('b'):
                            raise ValueError('Enter both object names.')
                        result = demo.spatial(decode(data['image']), data['a'].strip(), data['b'].strip())
                    return self.reply(result)
                self.reply({'error': 'not found'}, 404)
            except Exception as exc:
                self.reply({'error': str(exc)}, 400)

    server = ThreadingHTTPServer((host, port), Handler)
    url = f'http://{host}:{port}'
    print(f'Demo running at {url} (device: {demo.device}). Press Ctrl+C to stop.', flush=True)
    if open_browser:
        threading.Timer(1.0, webbrowser.open, args=[url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    sub = parser.add_subparsers(dest='command')
    p = sub.add_parser('web', help='Start the web demo (default).')
    p.add_argument('--port', type=int, default=7860)
    p.add_argument('--no-browser', action='store_true')
    p = sub.add_parser('classify', help='Rank labels for one image.')
    p.add_argument('image')
    p.add_argument('labels', nargs='+')
    p = sub.add_parser('spatial', help='Left/right test on COCO Set B images and their mirrors.')
    p.add_argument('--count', type=int, default=5)
    args = parser.parse_args()
    demo = Demo(args.device)
    if args.command == 'classify':
        from PIL import Image
        with Image.open(args.image) as im:
            rows = demo.classify(im.convert('RGB'), args.labels)
        for r in rows:
            print(f"  {r['probability'] * 100:6.2f}%  {r['label']}")
    elif args.command == 'spatial':
        ok = {'whole': 0, 'region': 0}
        total = 0
        for i in range(args.count):
            image, row = demo.example(i)
            result = demo.spatial(image, row['category_a'], row['category_b'], row['target'])
            for v in result['views']:
                total += 1
                ok['whole'] += v['whole_answer'] == v['truth']
                ok['region'] += v['region_answer'] == v['truth']
                print(f"{row['source_image_id']:>7} {v['view']:<9} {row['category_a']} / {row['category_b']:<16} "
                      f"truth {v['truth']:<6} whole image {v['whole_answer']:<6} region readout {v['region_answer']}")
        print(f"\nwhole image: {ok['whole']}/{total} correct   region readout: {ok['region']}/{total} correct")
    else:
        serve(demo, '127.0.0.1', getattr(args, 'port', 7860), not getattr(args, 'no_browser', False))


if __name__ == '__main__':
    main()
