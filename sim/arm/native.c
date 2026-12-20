#include <mujoco/mujoco.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#define API __declspec(dllexport)
static mjData *d,*display;
static mjModel *m;
static mjvCamera cam;
static mjvOption opt;
static mjvScene sc;
static mjrContext ctx;
static int graphics;
API const char* init(void) {
    static char error[2048];
    if(mj_version()!=4000001 || mj_version()!=mjVERSION_HEADER) return "MuJoCo version mismatch";
    m=mj_loadXML("arm.xml",0,error,sizeof error);
    if(!m)return error;
    if(m->nu!=1 || m->nq!=2 || m->jnt_type[0]!=mjJNT_SLIDE ||
       m->jnt_type[1]!=mjJNT_HINGE || m->actuator_trnid[0]!=0) return "Expected one cart drive";
    d=mj_makeData(m);
    mj_forward(m,d);
    return 0;
}
API const char* version(void){return mj_versionString();}
API void state(double *s){
    s[0]=d->time;s[1]=d->qpos[1];s[2]=d->qvel[1];s[3]=d->qpos[0];s[4]=d->qvel[0];
}
API void advance(double motor,double horizontal,double disturbance){
    d->ctrl[0]=motor;
    d->qfrc_applied[0]=horizontal;
    d->qfrc_applied[1]=disturbance;
    for(int i=0;i<5;i++) mj_step(m,d);
}
API void home(void){
    mjv_defaultFreeCamera(m,&cam);
    cam.lookat[0]=0;cam.lookat[1]=0;cam.lookat[2]=1.18;
    cam.distance=5.94;cam.azimuth=100;cam.elevation=-13;
}
API void view(void){
    display=mj_makeData(m);
    home();mjv_defaultOption(&opt);
    mjv_defaultScene(&sc);mjv_makeScene(m,&sc,600);
    mjr_defaultContext(&ctx);mjr_makeContext(m,&ctx,mjFONTSCALE_150);
    graphics=1;
}
API void turn(double dx,double dy,double zoom){
    cam.azimuth+=dx;cam.elevation=fmax(-82,fmin(35,cam.elevation+dy));
    cam.distance=fmin(9,fmax(1.35,cam.distance*exp(-zoom*.09)));
}
static void line(const double *a,const double *b,double r,float *rgb,int type){
    mjvGeom *g=&sc.geoms[sc.ngeom++];
    mjv_initGeom(g,type,NULL,NULL,NULL,rgb);
    mjv_connector(g,type,r,a,b);
}
static void radial(double *p,double a,double r){
    p[0]=display->qpos[0]+r*sin(a); p[1]=.055; p[2]=1.24+r*cos(a);
}
API void snapshot(void){mj_copyData(display,m,d);}
API void draw(int width,int height,double fx,double fz){
    mj_forward(m,display);
    mjv_updateScene(m,display,&opt,NULL,&cam,mjCAT_ALL,&sc);
    float minor[]={.28,.41,.54,1}, major[]={.50,.64,.73,1}, mint[]={.12,.97,.84,1};
    double a[3],b[3];
    for(int i=0;i<120;i++){
        double theta=i*3.141592653589793/60;
        radial(a,theta,i%10?.971:.942);radial(b,theta,i?.985:1.04);
        line(a,b,i%10?2:.005,i?(i%10?minor:major):mint,i%10?mjGEOM_LINE:mjGEOM_CAPSULE);
    }
    double mag=hypot(fx,fz);
    if(mag>.03){
        float amber[]={1,.29,.1,1};
        memcpy(a,display->site_xpos,3*sizeof(double));a[1]=-.10;
        double k=fmin(.62,.035*mag)/mag;
        b[0]=a[0]+fx*k;b[1]=a[1];b[2]=a[2]+fz*k;
        line(a,b,.014,amber,mjGEOM_ARROW);
    }
    mjr_render((mjrRect){0,0,width,height},&sc,&ctx);
}
API void panel(int x,int w,int h,const unsigned char *rgb){
    mjr_drawPixels(rgb,NULL,(mjrRect){x,0,w,h},&ctx);
}
API void capture(int w,int h,unsigned char *rgb){
    mjr_readPixels(rgb,NULL,(mjrRect){0,0,w,h},&ctx);
}
// Ray intersection with the arm's x-z plane. Camera at grazing angle: no force.
API int target(double u,double v,double *p){
    mjvGLCamera c=mjv_camera2GLCamera(m,display,&cam);
    double ray[3],k=(c.frustum_top-c.frustum_bottom)/c.frustum_near;
    for(int i=0;i<3;i++){
        int j=(i+1)%3,l=(i+2)%3;
        double right=c.forward[j]*c.up[l]-c.forward[l]*c.up[j];
        ray[i]=c.forward[i]+k*(u*right+v*c.up[i]);
    }
    if(fabs(ray[1])<.09 || ray[1]*c.pos[1]>=0)return 0;
    p[0]=c.pos[0]-c.pos[1]*ray[0]/ray[1];p[1]=c.pos[2]-c.pos[1]*ray[2]/ray[1]-1.24;
    return 1;
}
API void finish(void){
    if(graphics){mj_deleteData(display);mjr_freeContext(&ctx);mjv_freeScene(&sc);}
    mj_deleteData(d);mj_deleteModel(m);
}


API void reset(double angle,double speed,double cart,double velocity){
    mj_resetData(m,d);
    d->qpos[1]=angle+mjPI; d->qvel[1]=speed;
    d->qpos[0]=cart; d->qvel[0]=velocity;
    mj_forward(m,d);
}
