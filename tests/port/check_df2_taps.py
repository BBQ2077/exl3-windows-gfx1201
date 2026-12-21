"""Local selector and no-leak checks. Run with runtime.py script tests/port/check_df2_taps.py."""
import os
from types import SimpleNamespace as NS
from unittest.mock import patch
from exllamav3.architecture.dflash2 import DFlash2Model
from exllamav3.modules.hyperconnections import GatedResidual

class Target(NS):
    pass

def check():
    d = object.__new__(DFlash2Model)
    d.config = NS(config_dict={}, hidden_size=2048, vocab_size=248320, mask_token_id=248077, target_layer_ids=[19,23,27,31,35])
    d.draft_verifier_params = {}
    d.input_layer = NS()
    t = Target(config=NS(hidden_size=2048, vocab_size=248320, num_hidden_layers=40), logit_layer_idx=1,
               modules=[NS(attn_hc=object.__new__(GatedResidual)), NS()])
    with patch.dict(os.environ, EXL3_DFLASH2_TAP='auto'):
        d.attach_to(t)
        assert d.draft_verifier_params['df2_hc_tap'] == 'hc_mix'
        d.config.config_dict = {'aux_hidden_state':'hc_mean'}
        d.attach_to(t)
        assert d.draft_verifier_params['df2_hc_tap'] == 'hc_mean'
        with patch.dict(os.environ, EXL3_DFLASH2_TAP='hc_mix'):
            assert d.verifier_params_for(t)['df2_hc_tap'] == 'hc_mix'
        d.config.config_dict = {'dflash_config':{'feature_tap_mode':'attn_mix'}}
        assert d.verifier_params_for(t)['df2_hc_tap'] == 'hc_mix'
        d.config.config_dict = {}
        t.config.arch_string = 'Qwen4ExpForConditionalGeneration'
        t.config.hidden_size = d.config.hidden_size = 2560
        t.config.num_hidden_layers = 48
        assert d.verifier_params_for(t)['df2_hc_tap'] == 'hc_mean'
        t.modules = [NS(), NS()]
        d.attach_to(t)
        assert d.draft_verifier_params == {'export_state_layers':set(d.config.target_layer_ids)}
        assert d.input_layer.embed_modules == 1
    print('DF2_TAPS_OK')

if __name__ == '__main__':
    check()
