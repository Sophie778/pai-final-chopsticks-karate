"""Apply the same frozen prefix to every word, independent of its role."""
import numpy as np
from corpus import words,training,validation,TMP

PROMPTS=[' {}','The color of {} is','What color is a {}? It is','{} is usually the color',
         'The {}-colored object is','The color of a {} is usually','A {} is','The {} bean','The {}','What is the color of {}?',
         'A banana is yellow. The color of {} is','The object has the color of {}. It is',
         'A {} is usually','I see a {}-colored','The color of the {} is','A {}']
def features(vlm,texts,indices=None):
    import torch
    from frozen import check
    vocab=sorted({w for t in texts for w in words(t)})
    model=vlm.get_vlm_model().text_model
    tok=vlm.processor.tokenizer
    print('padding',tok.padding_side)
    out=[]
    with torch.inference_mode():
        for number,prompt in enumerate(PROMPTS):
            if indices is not None and number not in indices:
                out.append(np.zeros((len(vocab),4,960),np.float32))
                continue
            vectors=[]
            for i in range(0,len(vocab),24):
                batch=tok([prompt.format(w) for w in vocab[i:i+24]],padding=True,return_tensors='pt')
                h=model(input_ids=batch.input_ids,attention_mask=batch.attention_mask,use_cache=False,
                        output_hidden_states=True).hidden_states
                assert len(h)==17
                idx=batch.attention_mask.shape[1]-1-batch.attention_mask.flip(1).argmax(1)
                vectors.append(torch.stack([x[torch.arange(len(idx)),idx] for x in h[4::4]],1).numpy())
            out.append(np.concatenate(vectors))
            print(prompt,len(vocab),check())
    return dict(zip(vocab,np.stack(out,1)))

if __name__=='__main__':
    from frozen import load
    x=features(load('base'),[q.text for q in training()+validation()])
    np.savez(TMP/'extended.npz',**x)
