import unittest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from asp.llama_runtime import Policy, Session, forward, audit_model, parameter_hash


class LlamaRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(101)
        c=LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,
                      max_position_embeddings=128,attention_dropout=0.)
        c._attn_implementation='eager'
        cls.model=LlamaForCausalLM(c).eval().requires_grad_(False)
        cls.ids=torch.tensor([[1,2,3,4,5,6,7,8]])
        cls.p=Policy(2,4,7)

    def test_causal_and_secret_edges(self):
        m=self.p.mask(0,8,'cpu')[0,0]
        self.assertTrue(torch.isneginf(m[4:,2:4]).all())
        self.assertTrue(torch.isneginf(m[0,1:]).all())
        self.assertEqual(float(m[3,2]),0.)

    def test_invalid_regions(self):
        with self.assertRaises(ValueError): Policy(0,4,7)

    def test_no_policy_matches_original(self):
        p=Policy(2,4,7,'none')
        with torch.inference_mode(): original=self.model(self.ids,use_cache=False).logits
        self.assertTrue(torch.equal(original,forward(self.model,self.ids,p).logits))

    def test_isolated_outputs_ignore_secret(self):
        other=self.ids.clone();other[:,2:4]=torch.tensor([21,22])
        a=forward(self.model,self.ids,self.p).logits
        b=forward(self.model,other,self.p).logits
        self.assertTrue(torch.equal(a[:,4:],b[:,4:]))

    def test_direct_mask_has_relay_path(self):
        other=self.ids.clone();other[:,2:4]=torch.tensor([21,22])
        p=Policy(2,4,7,'direct')
        a=forward(self.model,self.ids,p).logits[:,-1]
        b=forward(self.model,other,p).logits[:,-1]
        self.assertGreater(float((a-b).abs().max()),1e-7)

    def test_cached_matches_full(self):
        s=Session(self.model,self.ids,self.p)
        for token in (9,10,11):
            a=s.append(torch.tensor([[token]]))
            b=forward(self.model,s.ids,self.p).logits[:,-1]
            self.assertTrue(torch.allclose(a,b,atol=2e-6,rtol=0))

    def test_revoke_replays_external_only(self):
        s=Session(self.model,self.ids,Policy(2,4,7,'none'))
        s.append(torch.tensor([[9,10]]))
        a=s.revoke_secret();b=forward(self.model,self.ids,self.p).logits[:,-1]
        self.assertEqual(s.ids.shape[1],8)
        self.assertTrue(torch.allclose(a,b,atol=2e-6,rtol=0))

    def test_zero_key_hooks_restored(self):
        before=parameter_hash(self.model)
        expected=forward(self.model,self.ids,self.p).logits
        forward(self.model,self.ids,Policy(2,4,7,'zero_key'))
        self.assertEqual(before,parameter_hash(self.model))
        self.assertTrue(torch.equal(expected,forward(self.model,self.ids,self.p).logits))
        self.assertFalse(any(l.self_attn.k_proj._forward_hooks for l in self.model.model.layers))

    def test_cache_positions_rejected(self):
        with self.assertRaises(ValueError): forward(self.model,self.ids,self.p,start=1)

    def test_policy_is_readonly(self):
        s=Session(self.model,self.ids,self.p)
        with self.assertRaises(AttributeError): s.policy=Policy(2,4,7,'none')

    def test_audit_rejects_training(self):
        self.model.train()
        try:
            with self.assertRaises(ValueError): audit_model(self.model)
        finally: self.model.eval()


if __name__=='__main__': unittest.main()
