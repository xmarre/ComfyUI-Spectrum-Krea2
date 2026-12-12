# SPDX-License-Identifier: GPL-3.0-or-later
"""Additional reviewed source digests. Never ignore del statements or wrapper bodies."""

# ComfyUI c21722a. Temporary releases after last use, unchanged solver updates.
RELEASES = {'native.res_multistep': 'a304910db8172a4af3953a4558d6610555df08a8136cd6660436c1a57ed06205',
 'native.sample_deis': '86ca951184cb285c6a89391a73b28234d7201da68b44e7b205dfe4acf1238b4f',
 'native.sample_dpmpp_2m': '817473ff26a256a7f31a2ca3e1cd4c9854ced6e253d90c628aa27c669a146f4d',
 'native.sample_er_sde': '766a14db9f422403dad5584cd9557691c892d09a55c42e80e1b402c0e76bbf50',
 'native.sample_euler': 'd2e763025b0aef7e6eb935803700fb08fead24ca4e1763b533e002a71f4d6b5a',
 'native.sample_gradient_estimation': '5e8c383755a9bc539f94b25225d3961a0d152c80b1a57e6636785eea37edcb76',
 'native.sample_ipndm': '9367fb3327935d84e24208afdbc119246c64222f0fe5689a134a3a897c362ce3',
 'native.sample_ipndm_v': '1bd2cf5c5985a0233b7fdd5d76842500c8f62def7e3dd0fedf838bd8023c9cd0'}

# The prefetch loop copies block outputs back into the joint sequence.
PREFETCH = {'SingleStreamDiT.forward': '81fa88ce8059e4bd1c2913fe1b3982f26e505c6294462fb31ed042c17ed720f5',
 'model._forward': 'f6b8ba5336c410ceeb06e44794067d0e6b5ec5ad216a8403852883e00cf63f7b',
 'model.forward': '81fa88ce8059e4bd1c2913fe1b3982f26e505c6294462fb31ed042c17ed720f5'}

# Optional Krea 2 projection groups, including the helpers behind the forwards.
PROJECTIONS = {'Attention.forward': '41def6b619d788c034d8457890cf9d3d984eadb99cf65357c532fafe5ee42d01',
 'SwiGLU.forward': '334536c30ebc58511c5cc8e87b0ab7fbff727eb8fa2a615172d6c748eccb8f44',
 'linear.shared_int8_input': 'ecc9b622c1eb984b6a5447d4719a8c087f5e2cafca86621cdfb93f99c2a103f1',
 'native._project_group': 'bfe5cfd795c6668969a788900101fa073f4ac846273d5302ed3512731929be64',
 'native._range': 'd2460e3734dd0622853612251ee4523a20fb8d00515df41775a9396e7c2c8da7'}

# Native separate-input ConvRot gates and the profiled forward entry.
GATED_PROJECTIONS = {'Attention.forward': '0217f102f0ad6662799a6e42a5cb64500e509e81aa64515288e030a48cd5bb8b',
 'SwiGLU.forward': 'd6e25ad5064c78f2c1778b7fe91e6a64fde9e529ed77311cb3f4d1d26196012c',
 'linear._resident_int8_modules': 'e4a9d54b9f6b108445f2d52a1485cc8dda58d622c6fcd5fcef7254a40a434d75',
 'linear.gated_int8_input': 'ba514f77fbc00ba241e7efb86d94251fcf2b34c1b4c1ba06801cf3e673f99efe',
 'linear.shared_int8_input': '0690eba03359ebe91476271ed0eed13e273afcf5d391fca81a5f1d05af848a5f',
 'model._forward': '5c1a5523272444540d0a06c33ca556a0389c853f57f12612142e7221ff00d6c7',
 'model._forward_native': 'ab84ab2ab56ad5b33d467b57829a9e5ba232443df179ef4683243439dabe9616',
 'native._gate_result': 'f09b7545147a4d42cdbc4dd17c9e2a1f2a1d3252c167fa79f2e462e8eff3df09',
 'native._prepare_gate': '7a8003df8927e76daafd14ba69209d688dfe51b433960b2a7ed0926abc9752ae',
 'native._project_group': 'bfe5cfd795c6668969a788900101fa073f4ac846273d5302ed3512731929be64',
 'native._range': 'd2460e3734dd0622853612251ee4523a20fb8d00515df41775a9396e7c2c8da7',
 'native._report_gate': '0c5abecdcc1389a1d4cbb76138cf31a78ddbe9c2dc61065a143b9d9c3212b3b5'}
