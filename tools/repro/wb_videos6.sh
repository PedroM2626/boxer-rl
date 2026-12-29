ulimit -c 0
cd /mnt/e/boxer-agent
export PYTHONPATH=. JAX_PLATFORMS=cpu MUJOCO_GL=egl
P=~/venvs/boxing_curriculum/bin/python
FF=$($P -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())')
WB=checkpoints/whole-body
CH="--blue-checkpoint checkpoints/spar --blue-tactics checkpoints/tactics --blue-arm checkpoints/arm-skill"
nice $P -u -m boxer.spar_match --ring --seconds 12 --knockdowns 3 --seeds 0 --checkpoint checkpoints/spar-native \
  --red-tactics $WB $CH --fps 25 --video fights/whole_body_vs_champion_preview.mp4 --output fights/whole_body_vs_champion_preview.json 2>&1 | grep '^{"seed'
$FF -y -loglevel error -i fights/whole_body_vs_champion_preview.mp4 \
  -filter_complex "fps=15,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=3" \
  -loop 0 fights/whole_body_vs_champion_preview.gif
ls -la fights/whole_body_vs_champion_preview.*
nice $P -u -m boxer.spar_match --ring --seconds 60 --knockdowns 3 --seeds 0 --checkpoint checkpoints/spar-native \
  --red-tactics $WB --blue-tactics checkpoints/striker --video fights/whole_body_vs_striker_60s.mp4 --output fights/whole_body_vs_striker_60s.json 2>&1 | grep '^{"seed' | cut -c1-400
nice $P -u -m boxer.spar_match --ring --seconds 60 --knockdowns 3 --seeds 0 --checkpoint checkpoints/spar-native \
  --red-tactics $WB --blue-tactics $WB --video fights/whole_body_vs_itself_60s.mp4 --output fights/whole_body_vs_itself_60s.json 2>&1 | grep '^{"seed' | cut -c1-400
nice $P -u -m boxer.spar_match --ring --seconds 60 --knockdowns 3 --seeds 1 --checkpoint checkpoints/spar-native \
  --red-tactics $WB $CH --video fights/whole_body_vs_champion_60s.mp4 --output fights/whole_body_vs_champion_60s.json 2>&1 | grep '^{"seed' | cut -c1-400
