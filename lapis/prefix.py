"""Reuse a single rater's profile prefix for the GIAA queries."""

import copy

import numpy as np
import torch


def cached_predictor(model, ds, imgs, batch):
    lm = model.vlm.model.language_model
    tokens = {}
    shapes = {}

    def fill(ids):
        missing = list(dict.fromkeys(int(im) for im in ids if int(im) not in tokens))
        for j in range(0, len(missing), 32):
            block = missing[j : j + 32]
            vt, th = model.encode_images_to_tokens([imgs.get_native(i) for i in block])
            for im, t, g in zip(block, vt, th):
                tokens[im] = t.clone()
                shapes[im] = tuple(map(int, g))

    class Captured(Exception):
        pass

    def original(u, s, im):
        got = {}

        def save(module, args, kw):
            got.update(kw)
            raise Captured

        h = model.vlm.register_forward_pre_hook(save, with_kwargs=True)
        try:
            model.forward_examples(ds, imgs, [(u, s, im)])
        except Captured:
            pass
        finally:
            h.remove()
        return got["inputs_embeds"], got["position_ids"]

    def forward(u, s, q):
        ids = ds.i[q]
        fill(ids)
        x, pos = original(u, s, int(ids[0]))
        last = len(tokens[int(ids[0])])
        # Detect the final vision_end embedding directly to preserve the exact template.
        endid = model.proc.tokenizer.convert_tokens_to_ids(model.vis_end_str)
        vec = model.vlm.model.get_input_embeddings().weight[endid]
        end = int(torch.where((x[0] == vec).all(-1))[0][-1])
        cut = end - last
        assert cut > 0
        tail = x[0, end:]
        off = int(pos[0, 0, cut])
        mem = lm(inputs_embeds=x[:, :cut], position_ids=pos[:, :, :cut], use_cache=True).past_key_values
        idx = np.argsort([len(tokens[i]) for i in ids])
        result = np.empty(len(ids))
        posbank = {}
        for j in range(0, len(idx), batch):
            ii = idx[j : j + batch]
            num = len(ii)
            lens = [len(tokens[i]) + len(tail) for i in ids[ii]]
            emb = x.new_zeros((num, max(lens), x.shape[-1]))
            pp = pos.new_zeros((3, num, max(lens)))
            for z, im in enumerate(ids[ii]):
                a = tokens[im]
                sh = shapes[im]
                if sh not in posbank:
                    grid = torch.tensor(sh, dtype=torch.long)
                    vv = model.vlm.model.get_vision_position_ids(
                        off,
                        grid,
                        1,
                        model.vlm.model.config.vision_config.spatial_merge_size,
                        device="cpu",
                    )
                    after = (
                        torch.arange(len(tail))[None, :].expand(3, -1)
                        + off
                        + max(sh[1:]) // model.vlm.model.config.vision_config.spatial_merge_size
                    )
                    posbank[sh] = torch.cat([vv, after], 1).to(pos.device)
                emb[z, : len(a)] = a
                emb[z, len(a) : lens[z]] = tail
                pp[:, z, : lens[z]] = posbank[sh]
                if ii[z] == 0:
                    assert torch.equal(pp[:, z, : lens[z]], pos[:, 0, cut:])
            cache = copy.deepcopy(mem)
            cache.reorder_cache(torch.zeros(num, dtype=torch.long, device="cuda"))
            h = lm(
                inputs_embeds=emb, position_ids=pp, past_key_values=cache, use_cache=True
            ).last_hidden_state
            hh = h[torch.arange(num, device="cuda"), torch.tensor(lens, device="cuda") - 1].float()
            result[ii] = (
                (torch.softmax(hh @ model.digit_w32.T, -1) * torch.arange(10, device="cuda"))
                .sum(-1)
                .cpu()
                .numpy()
            )
            del cache, h, emb
        return result

    return forward
