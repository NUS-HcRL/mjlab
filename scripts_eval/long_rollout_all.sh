cd /home/romoya-1/SpringWang/mjlab
T=Mjlab-Falling-Flat-PM1-AMP-Contact-Peak-Finetune-Scenario-8-ArmProp-EUP
for spec in apeup71000=logs/rsl_rl/pm1_falling_amp_contact_peak_finetune/2026-12-13_19-42-43_apeup/model_71000.pt apeup77000=logs/rsl_rl/pm1_falling_amp_contact_peak_finetune/2026-12-13_19-42-43_apeup/model_77000.pt apft78000=logs/rsl_rl/pm1_falling_amp_contact_peak_finetune/2026-12-10_20-50-15_apft/model_78000.pt ft12=logs/rsl_rl/pm1_falling_amp_contact_peak_finetune/ft12_90989/model_90989.pt; do
  /home/romoya-1/miniconda3/envs/mjlab/bin/python scripts_eval/long_rollout.py $T ${spec#*=} /tmp/claude-1000/-home-romoya-1-SpringWang/3bf570fc-8694-454f-a3fa-d22e8dd986da/scratchpad/lr_${spec%%=*}.npz 2>&1 | grep -v "Warning\|INFO\|^[|+]"
done
echo ALLDONE
