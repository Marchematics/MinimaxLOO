import os, gc, time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from PIL import Image, ImageFilter
from io import BytesIO
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier


def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

    if not torch.cuda.is_available():
        raise SystemExit("Feature extraction requires CUDA.")
    device = "cuda"
    print(
        f"=== [Extraction] {device}: {torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'} ===",
        flush=True,
    )
    t0 = time.time()
    os.makedirs("features", exist_ok=True)

    def corrupt_pil(im, kind):
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        if kind == "gaussian_noise":
            rng = np.random.default_rng(42 + int(arr[0, 0, 0] * 1000))
            arr = np.clip(arr + rng.normal(0, 0.25, arr.shape), 0, 1)
            return Image.fromarray((arr * 255).astype(np.uint8))
        elif kind == "blur":
            return im.convert("RGB").filter(ImageFilter.GaussianBlur(radius=2.5))
        elif kind == "contrast":
            mean = arr.mean(axis=(0, 1), keepdims=True)
            arr = np.clip((arr - mean) * 0.18 + mean, 0, 1)
            return Image.fromarray((arr * 255).astype(np.uint8))
        elif kind == "jpeg":
            buf = BytesIO()
            im.convert("RGB").save(buf, format="JPEG", quality=8)
            buf.seek(0)
            return Image.open(buf).copy()
        return im

    def save_npz(name, z, h, W, b, y, modality):
        path = f"features/{name}.npz"
        np.savez_compressed(
            path,
            logits=z.astype(np.float32),
            h=h.astype(np.float32)
            if h is not None
            else np.zeros((len(z), 1), dtype=np.float32),
            has_h=np.array([1 if h is not None else 0], dtype=np.int32),
            W=W.astype(np.float32)
            if W is not None
            else np.zeros((1, 1), dtype=np.float32),
            has_W=np.array([1 if W is not None else 0], dtype=np.int32),
            b=b.astype(np.float32)
            if b is not None
            else np.zeros((1,), dtype=np.float32),
            has_b=np.array([1 if b is not None else 0], dtype=np.int32),
            y_true=y.astype(np.int64),
            modality=modality,
        )
        print(
            f"  [Saved] {name:34s} | N={len(y):4d}, C={z.shape[1]:4d}, acc={(z.argmax(1) == y).mean():.4f} [{time.time() - t0:.0f}s]",
            flush=True,
        )

    import timm
    from datasets import load_dataset

    def stream_wds(repo, split, img_key, max_n, stride):
        ds = load_dataset(repo, split=split, streaming=True)
        imgs, ys = [], []
        for idx_i, ex in enumerate(ds):
            if idx_i % stride != 0:
                continue
            im = ex.get(img_key, None)
            if im is None:
                for k in ("jpg", "webp", "png", "image", "img"):
                    if k in ex and ex[k] is not None:
                        im = ex[k]
                        break
            y = ex.get("cls", ex.get("label", None))
            if im is not None and y is not None:
                imgs.append(im.convert("RGB").resize((256, 256), Image.BICUBIC))
                ys.append(int(y))
                if len(imgs) % 500 == 0:
                    print(
                        f"    ...streamed {len(imgs)}/{max_n} from {repo}", flush=True
                    )
            if len(imgs) >= max_n:
                break
        return imgs, np.array(ys, dtype=np.int64)

    img_sets = {}
    for tag, repo, split, ikey, max_n, stride in [
        ("IN1K_Val", "mrm8488/ImageNet1K-val", "train", "image", 1500, 2),
        ("IN1K_V2", "clip-benchmark/wds_imagenetv2", "test", "webp", 1500, 2),
        ("IN1K_Sketch", "clip-benchmark/wds_imagenet_sketch", "test", "jpg", 1200, 4),
    ]:
        img_sets[tag] = stream_wds(repo, split, ikey, max_n, stride)
    c_kinds = ["gaussian_noise", "blur", "contrast", "jpeg"]
    img_sets["IN1K_Sev5"] = (
        [
            corrupt_pil(im, c_kinds[k % 4])
            for k, im in enumerate(img_sets["IN1K_Val"][0])
        ],
        img_sets["IN1K_Val"][1].copy(),
    )

    for mtag, timm_id in [
        ("ConvNeXtB", "convnext_base.fb_in22k_ft_in1k"),
        ("SwinB", "swin_base_patch4_window7_224.ms_in22k_ft_in1k"),
        ("ViTB16", "vit_base_patch16_224.augreg2_in21k_ft_in1k"),
        ("ResNet50", "resnet50.a1_in1k"),
    ]:
        model = timm.create_model(timm_id, pretrained=True).to(device).eval()
        cfg = timm.data.resolve_model_data_config(model)
        tf = timm.data.create_transform(**cfg, is_training=False)
        head = model.get_classifier()
        W = head.weight.detach().float().cpu().numpy()
        b = (
            head.bias.detach().float().cpu().numpy()
            if head.bias is not None
            else np.zeros(W.shape[0])
        )
        with torch.no_grad():
            for stag, (pil_list, ys) in img_sets.items():
                az, ah = [], []
                for i in range(0, len(pil_list), 128):
                    x = torch.stack([tf(im) for im in pil_list[i : i + 128]]).to(device)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        feats = model.forward_features(x)
                        h = model.forward_head(feats, pre_logits=True)
                        z = model.forward_head(feats, pre_logits=False)
                    ah.append(h.float().cpu().numpy())
                    az.append(z.float().cpu().numpy())
                save_npz(
                    f"{mtag}_{stag}",
                    np.concatenate(az, 0),
                    np.concatenate(ah, 0),
                    W,
                    b,
                    ys,
                    "vision_in1k_id" if stag == "IN1K_Val" else "vision_in1k_shift",
                )
        del model
        torch.cuda.empty_cache()
        gc.collect()
    del img_sets
    gc.collect()

    from transformers import CLIPModel, CLIPProcessor

    clip_model = (
        CLIPModel.from_pretrained("openai/clip-vit-large-patch14", dtype=torch.float16)
        .to(device)
        .eval()
    )
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    img_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(
        1, 3, 1, 1
    )
    img_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(
        1, 3, 1, 1
    )
    scale = float(clip_model.logit_scale.exp().item())
    tf_clip = T.Compose(
        [
            T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224),
            T.ToTensor(),
        ]
    )

    @torch.no_grad()
    def clip_head(names, tmpl="a photo of a {}."):
        prompts = [tmpl.format(c.replace("_", " ")) for c in names]
        fs = []
        for i in range(0, len(prompts), 64):
            inp = processor(
                text=prompts[i : i + 64],
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(device)
            tf_out = clip_model.text_projection(
                clip_model.text_model(
                    input_ids=inp.input_ids, attention_mask=inp.attention_mask
                ).pooler_output
            )
            fs.append(F.normalize(tf_out.float(), dim=-1))
        return torch.cat(fs, 0)

    @torch.no_grad()
    def clip_run(pil_list, W):
        az, ah = [], []
        for i in range(0, len(pil_list), 128):
            batch = (
                (
                    torch.stack(
                        [tf_clip(im.convert("RGB")) for im in pil_list[i : i + 128]]
                    ).to(device)
                    - img_mean
                )
                / img_std
            ).half()
            proj = clip_model.visual_projection(
                clip_model.vision_model(pixel_values=batch).pooler_output
            ).float()
            z = scale * (F.normalize(proj, dim=-1) @ W.T)
            az.append(z.cpu().numpy())
            ah.append(proj.cpu().numpy())
        return np.concatenate(az, 0), np.concatenate(ah, 0)

    rng = np.random.default_rng(123)
    for tag, ds_fn, tmpl, do_c in [
        (
            "CIFAR10",
            lambda: torchvision.datasets.CIFAR10(
                root="data", train=False, download=True
            ),
            "a photo of a {}.",
            True,
        ),
        (
            "CIFAR100",
            lambda: torchvision.datasets.CIFAR100(
                root="data", train=False, download=True
            ),
            "a photo of a {}.",
            True,
        ),
        (
            "OxfordPets",
            lambda: torchvision.datasets.OxfordIIITPet(
                root="data", split="test", download=True
            ),
            "a photo of a {}, a type of pet.",
            True,
        ),
        (
            "FashionMNIST",
            lambda: torchvision.datasets.FashionMNIST(
                root="data", train=False, download=True
            ),
            "a grayscale photo of a {}.",
            False,
        ),
    ]:
        ds = ds_fn()
        idx = rng.choice(len(ds), size=min(1600, len(ds)), replace=False)
        imgs = [ds[i][0].convert("RGB") for i in idx]
        ys = np.array([ds[i][1] for i in idx], dtype=np.int64)
        W = clip_head(ds.classes, tmpl)
        z, h = clip_run(imgs, W)
        save_npz(f"CLIP_{tag}", z, h, W.cpu().numpy(), None, ys, "clip_iid")
        if do_c:
            imgsc = [corrupt_pil(im, c_kinds[k % 4]) for k, im in enumerate(imgs)]
            zc, hc = clip_run(imgsc, W)
            save_npz(f"CLIP_{tag}_C", zc, hc, W.cpu().numpy(), None, ys, "clip_shift")

    ds_food = load_dataset("ethz/food101", split="validation[:1500]")
    imgs = [
        ex["image"].convert("RGB").resize((256, 256), Image.BICUBIC) for ex in ds_food
    ]
    ys = np.array([ex["label"] for ex in ds_food], dtype=np.int64)
    W = clip_head(ds_food.features["label"].names, "a photo of {}, a type of food.")
    z, h = clip_run(imgs, W)
    save_npz("CLIP_Food101", z, h, W.cpu().numpy(), None, ys, "clip_iid")
    imgsc = [corrupt_pil(im, c_kinds[k % 4]) for k, im in enumerate(imgs)]
    zc, hc = clip_run(imgsc, W)
    save_npz("CLIP_Food101_C", zc, hc, W.cpu().numpy(), None, ys, "clip_shift")
    del imgs, imgsc, ds_food
    gc.collect()

    ds_svhn = torchvision.datasets.SVHN(root="data", split="test", download=True)
    idx = rng.choice(len(ds_svhn), size=1600, replace=False)
    imgs = [ds_svhn[i][0].convert("RGB") for i in idx]
    ys = np.array([ds_svhn[i][1] for i in idx], dtype=np.int64)
    W = clip_head([str(d) for d in range(10)], "a street sign photo of the number {}.")
    z, h = clip_run(imgs, W)
    save_npz("CLIP_SVHN", z, h, W.cpu().numpy(), None, ys, "clip_iid")
    clip_model = None
    del imgs, ds_svhn
    torch.cuda.empty_cache()
    gc.collect()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    llm_tasks = []
    ds_mmlu = load_dataset("cais/mmlu", "all", split="test")
    stem_kw = (
        "math",
        "physics",
        "chemistry",
        "biology",
        "computer",
        "engineering",
        "astronomy",
        "statistics",
        "medicine",
        "anatomy",
    )
    si, hi = [], []
    for ex in ds_mmlu:
        ch = ex["choices"]
        p = f"Question: {ex['question']}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
        (si if any(k in str(ex["subject"]).lower() for k in stem_kw) else hi).append(
            (p, int(ex["answer"]), 4)
        )
    rng7 = np.random.default_rng(77)
    llm_tasks.append(
        ("MMLU_STEM", [si[i] for i in rng7.choice(len(si), 1000, replace=False)])
    )
    llm_tasks.append(
        ("MMLU_Hum", [hi[i] for i in rng7.choice(len(hi), 1000, replace=False)])
    )
    del ds_mmlu, si, hi
    gc.collect()

    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    llm_tasks.append(
        (
            "ARC_Challenge",
            [
                (
                    f"Question: {ex['question']}\nA. {ex['choices']['text'][0]}\nB. {ex['choices']['text'][1]}\nC. {ex['choices']['text'][2]}\nD. {ex['choices']['text'][3]}\nAnswer:",
                    ex["choices"]["label"].index(ex["answerKey"]),
                    4,
                )
                for ex in ds_arc
                if len(ex["choices"]["text"]) == 4
                and ex["answerKey"] in ex["choices"]["label"]
            ],
        )
    )

    ds_csqa = load_dataset("tau/commonsense_qa", split="validation")
    cs_items = [
        (
            f"Question: {ex['question']}\nA. {ex['choices']['text'][0]}\nB. {ex['choices']['text'][1]}\nC. {ex['choices']['text'][2]}\nD. {ex['choices']['text'][3]}\nE. {ex['choices']['text'][4]}\nAnswer:",
            ex["choices"]["label"].index(ex["answerKey"]),
            5,
        )
        for ex in ds_csqa
        if len(ex["choices"]["text"]) == 5 and ex["answerKey"] in ex["choices"]["label"]
    ]
    llm_tasks.append(("CommonsenseQA", cs_items[:1000]))

    ds_tqa = load_dataset(
        "truthfulqa/truthful_qa", "multiple_choice", split="validation"
    )
    tqa_items = []
    rng9 = np.random.default_rng(99)
    for ex in ds_tqa:
        ch = ex["mc1_targets"]["choices"]
        lb = ex["mc1_targets"]["labels"]
        if len(ch) >= 4 and 1 in lb:
            t_idx = lb.index(1)
            wrongs = [k for k in range(len(ch)) if k != t_idx]
            pick = [t_idx] + list(rng9.choice(wrongs, 3, replace=False))
            rng9.shuffle(pick)
            tqa_items.append(
                (
                    f"Question: {ex['question']}\nA. {ch[pick[0]]}\nB. {ch[pick[1]]}\nC. {ch[pick[2]]}\nD. {ch[pick[3]]}\nAnswer:",
                    pick.index(t_idx),
                    4,
                )
            )
    llm_tasks.append(("TruthfulQA", tqa_items))

    ds_obqa = load_dataset("allenai/openbookqa", "main", split="test")
    llm_tasks.append(
        (
            "OpenBookQA",
            [
                (
                    f"Question: {ex['question_stem']}\nA. {ex['choices']['text'][0]}\nB. {ex['choices']['text'][1]}\nC. {ex['choices']['text'][2]}\nD. {ex['choices']['text'][3]}\nAnswer:",
                    ex["choices"]["label"].index(ex["answerKey"]),
                    4,
                )
                for ex in ds_obqa
                if len(ex["choices"]["text"]) == 4
                and ex["answerKey"] in ex["choices"]["label"]
            ],
        )
    )

    for mtag, mid, bs in [
        ("Qwen25_3B", "Qwen/Qwen2.5-3B-Instruct", 16),
        ("Qwen25_1.5B", "Qwen/Qwen2.5-1.5B-Instruct", 24),
        ("SmolLM2_1.7B", "HuggingFaceTB/SmolLM2-1.7B-Instruct", 24),
    ]:
        tok = AutoTokenizer.from_pretrained(mid)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        mdl = AutoModelForCausalLM.from_pretrained(
            mid, dtype=torch.float16, low_cpu_mem_usage=True, device_map={"": 0}
        ).eval()
        opt_ids = [
            tok.encode(" " + ch, add_special_tokens=False)[-1]
            for ch in ["A", "B", "C", "D", "E"]
        ]

        for tname, items in llm_tasks:
            C = items[0][2]
            c_ids = opt_ids[:C]
            W_dev = mdl.lm_head.weight[c_ids].detach().float()
            W_sub = W_dev.cpu().numpy()
            prompts = [it[0] for it in items]
            ys = np.array([it[1] for it in items], dtype=np.int64)
            az, ah = [], []
            with torch.no_grad():
                for i in range(0, len(prompts), bs):
                    enc = tok(
                        prompts[i : i + bs],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=256,
                    ).to(device)
                    h_last = (
                        mdl.model(**enc, use_cache=False)
                        .last_hidden_state[:, -1, :]
                        .float()
                    )
                    az.append((h_last @ W_dev.T).cpu().numpy())
                    ah.append(h_last.cpu().numpy())
            save_npz(
                f"{mtag}_{tname}",
                np.concatenate(az, 0),
                np.concatenate(ah, 0),
                W_sub,
                None,
                ys,
                "llm_iid",
            )
        del mdl, W_dev
        torch.cuda.empty_cache()
        gc.collect()

    for name, data_id in [
        ("Tab_Pendigits", 32),
        ("Tab_Optdigits", 28),
        ("Tab_Satimage", 182),
        ("Tab_Letter", 6),
        ("Tab_Waveform", 60),
        ("Tab_Segment", 40984),
    ]:
        ds = fetch_openml(data_id=data_id, as_frame=False, parser="auto")
        X = np.nan_to_num(np.asarray(ds.data, dtype=np.float64))
        y = LabelEncoder().fit_transform(ds.target)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.45, random_state=42, stratify=y
        )
        sc = StandardScaler().fit(X_tr)
        X_tr_s, X_te_s = sc.transform(X_tr), sc.transform(X_te)
        mlp = MLPClassifier(
            hidden_layer_sizes=(128, 64), max_iter=120, random_state=42
        ).fit(X_tr_s, y_tr)
        h1 = np.maximum(X_te_s @ mlp.coefs_[0] + mlp.intercepts_[0], 0.0)
        h2 = np.maximum(h1 @ mlp.coefs_[1] + mlp.intercepts_[1], 0.0)
        save_npz(
            f"{name}_MLP",
            h2 @ mlp.coefs_[2] + mlp.intercepts_[2],
            h2,
            mlp.coefs_[2].T,
            mlp.intercepts_[2],
            y_te,
            "tabular",
        )
        hgb = HistGradientBoostingClassifier(max_iter=120, random_state=42).fit(
            X_tr_s, y_tr
        )
        save_npz(
            f"{name}_HGB",
            np.log(np.clip(hgb.predict_proba(X_te_s), 1e-6, 1.0)),
            None,
            None,
            None,
            y_te,
            "tabular",
        )

    print(
        f"=== Extraction complete in {(time.time() - t0) / 60:.2f} min ===", flush=True
    )


if __name__ == "__main__":
    main()
