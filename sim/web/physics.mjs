import load from "./engine/mujoco.mjs";
const xml = `<mujoco model="liquid-cart">
<option timestep="0.002" integrator="RK4" gravity="0 0 -9.81"/>
<worldbody>
 <body name="cart">
  <joint name="rail" type="slide" axis="1 0 0" damping=".04"/>
  <geom type="box" size="0.09 0.06 0.04" mass="1"/>
  <body name="pole" pos="0 0 .04">
   <joint type="hinge" axis="0 1 0" damping=".001"/>
   <geom type="capsule" fromto="0 0 0 0 0 .5" size=".009" mass=".02"/>
   <geom type="sphere" pos="0 0 .5" size=".03" mass=".08"/>
  </body>
 </body>
</worldbody>
<actuator><motor joint="rail" ctrllimited="true" ctrlrange="-15 15"/></actuator>
</mujoco>`;

export async function physics() {
  const mj=await load();
  const model=mj.MjModel.from_xml_string(xml), data=new mj.MjData(model);
  const state=()=>[data.qpos[0],data.qvel[0],data.qpos[1],data.qvel[1]];
  function reset(q=[0,0,0.12,0]){
    mj.mj_resetData(model,data);
    [data.qpos[0],data.qvel[0],data.qpos[1],data.qvel[1]]=q;
    mj.mj_forward(model,data);
    return state();
  }
  function step(force,kick=0){
    data.ctrl[0]=force;
    data.qfrc_applied[0]=kick;
    for(let i=0;i<5;i++) mj.mj_step(model,data);
    return state();
  }
  return {state,reset,step,version:mj.mj_versionString()};
}
