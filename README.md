# cuddly-chainsaw
Caged-Skull Boss: 3D Model (Blender / glTF)

A high-detail, procedurally generated 3D model of a dark-fantasy boss character: a gaunt, multi-armed undead knight with a spiked iron-cage helmet, exposed ribs and spine, bone claws, rusted spiked armor, chains, and a blood-soaked bone-spined greatsword.

Built from concept art as a base mesh for a game project. Intended as a starting point for sculpting, retopology, rigging and texturing in Blender.

Preview

Add screenshots here, e.g. docs/front.png, docs/head.png

Files
File	Description
boss_hd.glb	High-detail model (~580k triangles, ~15 MB). Separate objects per material, smooth normals, baked vertex-color weathering.
build_boss_hd.py	Python generator script that builds boss_hd.glb. Edit it to change proportions, pose or detail level.
boss_blockout.glb / boss_blockout.obj	Low-detail blockout (~30k triangles) for quick layout and proportion checks.
build_boss.py	Generator script for the blockout version.
Model Details
Scale / orientation: about 3 m tall, Z-up when imported into Blender, facing -Y (front view).
Format: glTF 2.0 binary (.glb).
Objects (one per material): Boss_Flesh, Boss_Bone, Boss_Armor, Boss_Cloth, Boss_Chains, Boss_Mail, Boss_Sword, Boss_Cage, Boss_Blood, Boss_Glow
Detail includes:
Displaced flesh with sinew, veins, wounds and exposed bone
Ribs, vertebrae, clavicles, shoulder blades, bone back-claws
Skull with sockets, teeth and a glowing mouth
Riveted cage helmet with spikes
Four extra arms and jointed, clawed hands
Layered, dented, rusted armor (pauldron, vambraces, hip plates, greaves, sabatons)
Chainmail apron, tattered cloth, individual chain links
Serrated greatsword with a vertebra ridge, wrapped grip, ring pommel and blood
Colors: weathering (rust, dirt, blood) is stored as vertex colors (COLOR_0).
Using in Blender
Open Blender and delete the default cube.
File → Import → glTF 2.0 (.glb/.gltf) and select boss_hd.glb.
Switch the viewport to Material Preview to see the colors.
If the model looks plain, open the Shading workspace, add a Color Attribute node to each material, and connect its Color output to the Principled BSDF Base Color.
Select all and use Shade Smooth if needed.
Sculpting

Use the Sculpting workspace directly, or add a Multiresolution modifier to Boss_Flesh for finer detail.

Game engines (Unity / Unreal / Godot)

At ~580k triangles the model is too heavy for real-time use as is. Retopologize it or use a Decimate modifier to make a game-ready version, then export via File → Export → glTF 2.0.

Regenerating the Model

Requires Python 3 with trimesh, numpy and matplotlib.

bash
pip install trimesh numpy matplotlib
python build_boss_hd.py

This writes boss_hd.glb (update the output path at the top or bottom of the script if needed).

Known Limitations
Procedurally generated, not hand-sculpted. Faces and hands especially would benefit from a manual sculpting pass.
No UV maps or image textures yet (colors are vertex colors).
No armature or skin weights. The model is not rigged.
Polycount is too high for direct in-game use without retopology or decimation.
Roadmap Ideas
[ ] UV unwrap and bake textures (albedo, normal, roughness)
[ ] Basic armature and weight painting
[ ] Low-poly, game-ready LOD
[ ] Separate, higher-detail sword prop
[ ] Animation set (idle, attacks, death)
License

Add your license here (e.g. MIT for the script, all rights reserved for the game asset).

Credits

Character design: original boss concept art for the game project. Model generated procedurally with Python and trimesh.
