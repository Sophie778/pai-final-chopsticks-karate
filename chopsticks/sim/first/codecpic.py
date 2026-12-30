"""Pass one picture through the same mp4 settings as the training pictures (sim/run5/video.py)."""
import io
import av


def through(pic):
    buf = io.BytesIO()
    with av.open(buf, 'w', format='mp4') as mp4:
        s = mp4.add_stream('libx264', rate=10)
        s.width = s.height = 224
        s.pix_fmt = 'yuv420p'
        s.thread_count = 1
        s.options = {'crf': '16', 'preset': 'veryfast', 'bf': '0', 'g': '10',
                     'x264-params': 'lookahead-threads=1:sync-lookahead=0'}
        f = av.VideoFrame.from_ndarray(pic, format='rgb24')
        f.pts = 0
        for x in (f, None):
            for pkt in s.encode(x):
                mp4.mux(pkt)
    buf.seek(0)
    with av.open(buf) as v:
        v.streams.video[0].thread_count = 1
        out = next(v.decode(video=0)).to_ndarray(format='rgb24')
    assert out.shape == pic.shape
    return out
