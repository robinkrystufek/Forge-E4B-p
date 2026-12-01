"""Existing-slot registration probes. No vocabulary expansion or runtime claims."""
from __future__ import annotations
import re
from pathlib import Path
from .embedding_export import file_hash

PARITY = ("Hello world", "  whitespace\n", "Příliš žluťoučký kůň.", "你好，世界", "a<unused0>b", "<start_of_turn>user\nHello", "JSON: {}")
def cases(slot):
    return (slot, " "+slot, slot+" ", "a"+slot+"b", "a "+slot+" b", "\n"+slot+"\n")

def require_reserved(vocab, slot):
    if not re.fullmatch(r"<unused[0-9]+>", slot) or slot not in vocab:
        raise ValueError("not an existing reserved slot")
    token_id = vocab[slot]
    if sum(v == token_id for v in vocab.values()) != 1:
        raise ValueError("ambiguous vocabulary slot")
    return token_id

def register_hf(tokenizer, slot, phrase="JSON routing only"):
    from tokenizers import AddedToken
    vocab = tokenizer.get_vocab()
    token_id = require_reserved(vocab, slot)
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    before = {s:encode(s) for s in (*PARITY,*cases(slot))}
    phrase_before = encode(phrase)
    if not all(before[s].count(token_id)==1 for s in cases(slot)) or before[slot] != [token_id]:
        tokenizer.add_tokens([AddedToken(slot, special=False, normalized=False,
                                          single_word=False, lstrip=False, rstrip=False)])
    after = {s:encode(s) for s in before}
    if tokenizer.get_vocab()!=vocab or len(tokenizer)!=len(vocab):
        raise ValueError("vocabulary changed")
    if any(before[s]!=after[s] for s in PARITY if slot not in s):
        raise ValueError("ordinary tokenization changed")
    if after[slot]!=[token_id] or not all(after[s].count(token_id)==1 for s in cases(slot)):
        raise ValueError("HF control token not atomic")
    roles = {}
    for role in ("system","user","none"):
        messages = [{"role":"user","content":"Hello"}]
        if role=="system":
            messages.insert(0,{"role":"system","content":slot})
        elif role=="user":
            messages[0]["content"]=slot
        ids=tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        if hasattr(ids,"keys"):
            ids=ids["input_ids"]
        ids=list(ids)
        if ids.count(token_id)!=(0 if role=="none" else 1):
            raise ValueError("HF chat template dropped or duplicated control token")
        roles[role]=ids
    return dict(token_id=token_id, original=before, registered=after, phrase_ids=phrase_before, hf_chat_ids=roles)

def probe_sentencepiece(source, destination, slot, expected_id):
    import sentencepiece as sp
    from sentencepiece import sentencepiece_model_pb2 as pb
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    original = source.read_bytes()
    model = pb.ModelProto()
    model.ParseFromString(original)
    ids=[i for i,p in enumerate(model.pieces) if p.piece==slot]
    if ids != [expected_id]:
        raise ValueError("native vocabulary ID mismatch")
    piece=model.pieces[expected_id]
    original_type=pb.ModelProto.SentencePiece.Type.Name(piece.type)
    if original_type not in ("UNUSED","NORMAL","USER_DEFINED"):
        raise ValueError("reserved piece has unexpected type")
    def panel(blob):
        proc=sp.SentencePieceProcessor(model_proto=blob)
        return {s:proc.encode(s,out_type=int) for s in (*PARITY,*cases(slot))}
    before=panel(original)
    changed=not all(before[s].count(expected_id)==1 for s in cases(slot))
    if changed:
        piece.type=pb.ModelProto.SentencePiece.USER_DEFINED
    candidate=model.SerializeToString() if changed else original
    after=panel(candidate)
    if any(before[s]!=after[s] for s in PARITY if slot not in s):
        raise ValueError("SentencePiece unrelated tokenization changed")
    if not all(after[s].count(expected_id)==1 for s in cases(slot)):
        raise ValueError("SentencePiece registration did not expose token")
    destination.write_bytes(candidate)
    return dict(token_id=expected_id, original_type=original_type, changed=changed,
                original_sha256=file_hash(source), modified_sha256=file_hash(destination),
                original=before, registered=after, literal_exactly_one=after[slot]==[expected_id],
                native_chat_status="unverified")

def completion_contract(tokenizer, slot, token_id):
    """Derive EOT from the actual vocabulary and verify both role templates."""
    # Gemma's EOT spelling is model-family-specific. Gemma 4 exposes
    # ``eot_token`` (``<turn|>``); do not confuse it with eos_token or assume
    # the ``<end_of_turn>`` spelling used by other chat templates.
    eot = getattr(tokenizer, "eot_token", None)
    if not isinstance(eot, str) or not eot:
        raise ValueError("tokenizer does not expose a configured EOT token")
    vocab = tokenizer.get_vocab()
    if eot not in vocab:
        raise ValueError("Gemma EOT missing from vocabulary")
    eid = vocab[eot]
    if eid == token_id or tokenizer.encode(eot, add_special_tokens=False) != [eid]:
        raise ValueError("EOT not atomic or collides with control")
    def ids(messages, generation):
        value = tokenizer.apply_chat_template(messages, tokenize=True,
            add_generation_prompt=generation, enable_thinking=False)
        return list(value["input_ids"] if hasattr(value, "keys") else value)
    for system in (None, slot):
        messages = ([{"role":"system","content":system}] if system else []) + [{"role":"user","content":"Hello"}]
        prefix = ids(messages, True)
        full = ids(messages + [{"role":"assistant","content":"42"}], False)
        if full[:len(prefix)] != prefix or prefix.count(token_id) != int(system is not None):
            raise ValueError("thinking-disabled template prefix/control mismatch")
        tail = full[len(prefix):]
        if tail.count(eid) != 1 or tail.index(eid) < 1:
            raise ValueError("missing unique real assistant EOT")
    return {"eot_token":eot,"eot_id":eid,"enable_thinking":False,
            "supervision":"final_assistant_through_eot","template_prefix_verified":True}

def unchanged_diagnostic(original_hf, registered_hf, original_sp, registered_sp, slot):
    """Pick only an already atomic, unchanged reserved piece; never register a second."""
    import sentencepiece as sp
    before = sp.SentencePieceProcessor(model_file=str(original_sp))
    after = sp.SentencePieceProcessor(model_file=str(registered_sp))
    vocab = original_hf.get_vocab()
    registered_vocab = registered_hf.get_vocab()
    candidates = sorted((k for k in vocab if k != slot and re.fullmatch(r"<unused[0-9]+>",k)), key=lambda k:vocab[k])
    for k in candidates:
        i = vocab[k]
        if registered_vocab.get(k) != i or i in original_hf.all_special_ids:
            continue
        if not 0<=i<min(before.get_piece_size(),after.get_piece_size()):
            continue
        if before.id_to_piece(i) != k or after.id_to_piece(i) != k:
            continue
        if any(t.encode(k,add_special_tokens=False)!=[i] for t in (original_hf,registered_hf)):
            continue
        if before.encode(k,out_type=int)!=[i] or after.encode(k,out_type=int)!=[i]:
            continue
        messages=[{"role":"system","content":k},{"role":"user","content":"Hello"}]
        def render(t):
            v=t.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False)
            return list(v["input_ids"] if hasattr(v,"keys") else v)
        x,y=render(original_hf),render(registered_hf)
        if x==y and x.count(i)==1:
            return {"reserved_token":k,"token_id":i,"status":"hf_and_sentencepiece_atomic_unchanged","native_chat_status":"unverified"}
    return {"reserved_token":None,"token_id":None,"status":"no_verified_candidate","native_chat_status":"unverified"}
