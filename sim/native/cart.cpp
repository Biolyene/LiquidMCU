#include "plant.hpp"
#include "hud.hpp"
#include <windowsx.h>
#include <imm.h>
#include <chrono>
using Clock=chrono::steady_clock;

struct Viewer {
    Plant p;
    HWND win=nullptr; HDC dc=nullptr; HGLRC gl=nullptr;
    mjvScene scn={}; mjrContext con={}; mjvCamera cam={}; mjvOption opt={};
    Strip top,foot;
    int w=0,h=0,upper=0,lower=0,anchor=0,mx=0,my=0;
    int left=0,right=0,button=0,press=0;
    bool running=true,paused=false,lost=false,drag=false,rotate=false,ball=false;
    bool ready=false,reset=false,boost=false;
    double scale=1,dragForce=0,cartForce=0,bobForce=0;
    string port;
    int area()const{return max(1,h-upper-lower);}
    void home(){
        mjv_defaultCamera(&cam);cam.lookat[2]=.185;cam.azimuth=105;cam.elevation=-16;
        cam.distance=1.98;
    }
    void resize(int width,int height){
        w=width;h=height;scale=clamp(w/1250.,.8,1.55);
        upper=int(scale*78);lower=int(scale*94);
    }
    void stopPush(){
        left=right=press=button=0;drag=rotate=boost=false;
        cartForce=bobForce=dragForce=0;
    }
    void push(int dir){
        press=dir*(boost?8:4);
        button=50; // at least 100 ms, even for a tap
    }
    void key(int k,bool down,bool repeat){
        if(k==VK_ESCAPE)running=false;
        if(k=='C'&&down)home();
        if(!ready||p.train)return;
        if(k=='R'&&down&&!repeat)reset=true;
        if(k==VK_SPACE&&down&&!repeat){
            if(lost)reset=true;
            else {paused=!paused;stopPush();}
        }
        if(k==VK_SHIFT)boost=down;
        if(paused||lost)return;
        if(k=='A'||k==VK_LEFT){left=down;if(down&&!repeat)push(-1);}
        if(k=='D'||k==VK_RIGHT){right=down;if(down&&!repeat)push(1);}
    }
    void click(int x,int y){
        if(!ready||p.train)return;
        if(y>=h-lower){
            if(y<h-lower+int(54*scale)){
                int col=int(x/(w*.2));
                if(col==4)home();
                else if(col==3)reset=true;
                else if(col==2)key(VK_SPACE,true,false);
                else if(!lost&&!paused)push(col==0?-1:1);
            }
            return;
        }
        if(y<upper||lost||paused||!scn.ngeom)return;
        mjtNum point[3];int geom,flex,skin;
        int body=mjv_select(p.m,p.d,&opt,double(w)/area(),double(x)/w,
            double(h-lower-y)/area(),&scn,point,&geom,&flex,&skin);
        ball=body==p.pole;printf("Drag %s at %.2fs\n",ball?"bob":"cart",p.d->time);drag=true;anchor=x;dragForce=0;SetCapture(win);
    }
    void move(int x,int y){
        if(rotate){
            cam.azimuth-=.3*(x-mx);cam.elevation=clamp(cam.elevation+.25*(y-my),-78.,-3.);
        }
        if(drag){
            double along=cos((cam.azimuth-90)*.01745329252)>=0?1:-1;
            dragForce=along*clamp((x-anchor)/(200.*scale),-1.,1.)*(ball?.55:7.);
        }
        mx=x;my=y;
    }
    void arrow(double x,double y,double z,double amount,double limit){
        if(abs(amount)<.002||scn.ngeom>=scn.maxgeom)return;
        mjtNum from[3]={x,y,z},to[3]={x+copysign(.06+.28*abs(amount)/limit,amount),y,z};
        float rgba[4]={1.f,.43f,.075f,1.f};
        auto* g=&scn.geoms[scn.ngeom++];
        mjv_initGeom(g,mjGEOM_ARROW,nullptr,nullptr,nullptr,rgba);
        mjv_connector(g,mjGEOM_ARROW,.009,from,to);
    }
    void draw(){
        if(!w||!h||IsIconic(win))return;
        mj_forward(p.m,p.d);
        mjv_updateScene(p.m,p.d,&opt,nullptr,&cam,mjCAT_ALL,&scn);
        auto* b=p.d->geom_xpos+3*p.handle;
        arrow(p.d->qpos[0],-.09,.012,cartForce,8);
        arrow(b[0],-.045,b[2],bobForce,.55);
        scn.flags[mjRND_HAZE]=0;
        if(con.offWidth!=w||con.offHeight!=area())mjr_resizeOffscreen(w,area(),&con);
        mjr_setBuffer(mjFB_OFFSCREEN,&con);
        mjr_render({0,0,w,area()},&scn,&con);
        mjr_blitBuffer({0,0,w,area()},{0,lower,w,area()},1,0,&con);
        mjr_setBuffer(mjFB_WINDOW,&con);
        top.begin(w,upper,scale);
        top.rect(int(22*scale),int(22*scale),int(5*scale),int(34*scale),mint,2);
        top.text(int(39*scale),int(27*scale),21,L"LiquidMCU",ice,true);
        top.text(int(39*scale),int(53*scale),15,L"MuJoCo 4.0.1   /   ESP32-P4  ·  "+wstring(port.begin(),port.end()),dim);
        auto metric=[&](double pos,const wchar_t* label,const wstring& v,COLORREF color){
            top.text(int(pos*w),int(23*scale),15,label,dim);
            top.text(int(pos*w),int(51*scale),21,v,color,true);
        };
        metric(.275,L"摆角",value(p.d->qpos[1]*57.29578,L"%+.2f°"),ice);
        metric(.398,L"车位",value(100*p.d->qpos[0],L"%+.2f cm"),ice);
        metric(.54,L"策略推力",value(p.force,L"%+.2f N"),mint);
        metric(.68,ball&&drag?L"拨球外力":L"推车外力",value(ball&&drag?bobForce:cartForce,L"%+.2f N"),hot);
        wstring mode=p.train?L"训练中":(lost?L"越界 · R 复位":(paused?L"已暂停":L"自由干扰"));
        top.text(int(w*.827),int(26*scale),19,mode,p.train||lost?hot:mint,true);
        top.text(int(w*.827),int(54*scale),15,p.train?to_wstring(p.fragments*4)+L" / 3840 步":L"策略已冻结  ·  40 次更新",dim);
        top.rect(0,upper-3,p.train?int(w*p.fragments/960.):w,3,p.train?hot:mint);
        top.blit(h-upper,h);
        foot.begin(w,lower,scale);
        const wchar_t* labels[]={L"←   向左推",L"向右推   →",lost?L"重新站立":paused?L"继续   Space":L"暂停   Space",L"复位   R",L"还原视角   C"};
        for(int i=0;i<5;i++){
            int pad=int(9*scale);
            foot.rect(i*w/5+pad,pad,w/5-2*pad,int(39*scale),i<2?RGB(17,73,79):lineColor,6);
            foot.text((2*i+1)*w/10,int(28*scale),16,labels[i],p.train&&i!=4?dim:i<2?mint:ice,true,true);
        }
        wstring tip=p.train?L"实板探索中   /   每批 96 步，训练完成后自动开放干扰":
            lost?L"超过 20° 或 85 cm  ·  按 R 恢复初始姿态，已学权重保留":
            L"左键横拖：推车或拨动橙色摆球      A / D：持续推车      Shift：加力      右键：旋转      滚轮：缩放";
        foot.text(w/2,int(70*scale),16,tip,lost?hot:dim,false,true);
        foot.blit(0,h);
        SwapBuffers(dc);
    }
    void integrate(){
        cartForce=clamp((right-left)*(boost?8.:4.)+(drag&&!ball?dragForce:0.),-8.,8.);
        if(!left&&!right&&button>0)cartForce=press;
        if(button>0)--button;
        bobForce=drag&&ball?dragForce:0;
        if(!p.tick(cartForce,bobForce)){
            lost=true;stopPush();
            printf("Out of range at %.3f s\n",p.d->time);
        }
    }
    void loop(bool resume){
        auto last=Clock::now(),paint=last;
        double acc=0;
        if(resume){
            p.updates=40;p.frozen=p.p4.params();
            require(p.frozen[128]!=0&&p.frozen[146]!=0,"Missing trained policy, use normal launch");
            p.play();puts("Interactive mode active (resume)");
        }else p.start();
        ready=true;
        while(running){
            MSG msg;
            while(PeekMessageW(&msg,nullptr,0,0,PM_REMOVE)){
                TranslateMessage(&msg);DispatchMessageW(&msg);
            }
            if(!running)break;
            if(p.train){
                p.fragment();
                if(!p.train){p.play();puts("Interactive mode active");}
                last=Clock::now();
            }else{
                if(reset){
                    reset=lost=paused=false;stopPush();p.play();last=Clock::now();acc=0;
                    puts("Reset state, retained policy");
                }
                auto now=Clock::now();
                if(!paused&&!lost&&!IsIconic(win)){
                    acc+=min(.08,chrono::duration<double>(now-last).count());
                    while(acc>=.002&&!lost){integrate();acc-=.002;}
                }
                last=now;
            }
            auto now=Clock::now();
            if(now-paint>=chrono::milliseconds(p.train?70:15)){
                draw();paint=now;
            }else if(!p.train)Sleep(1);
        }
    }
    void run(bool resume);
    ~Viewer(){
        if(gl){
            mjr_freeContext(&con);mjv_freeScene(&scn);
            wglMakeCurrent(nullptr,nullptr);wglDeleteContext(gl);
        }
        if(dc)ReleaseDC(win,dc);
        if(win)DestroyWindow(win);
    }
};
static Viewer* v;
static LRESULT CALLBACK eventProc(HWND win,UINT msg,WPARAM a,LPARAM b){
    int x=GET_X_LPARAM(b),y=GET_Y_LPARAM(b);
    switch(msg){
    case WM_GETMINMAXINFO:((MINMAXINFO*)b)->ptMinTrackSize={950,610};return 0;
    case WM_SIZE:v->resize(LOWORD(b),HIWORD(b));return 0;
    case WM_CLOSE:v->running=false;return 0;
    case WM_KILLFOCUS:v->stopPush();return 0;
    case WM_KEYDOWN:case WM_KEYUP:{
        int key=(int)a;
        if(key==VK_PROCESSKEY)key=MapVirtualKeyW((b>>16)&255,MAPVK_VSC_TO_VK);
        v->key(key,msg==WM_KEYDOWN,b&0x40000000);return 0;
    }
    case WM_RBUTTONDOWN:v->rotate=true;v->mx=x;v->my=y;SetCapture(win);return 0;
    case WM_LBUTTONDOWN:v->click(x,y);return 0;
    case WM_CAPTURECHANGED:case WM_LBUTTONUP:case WM_RBUTTONUP:
        v->drag=v->rotate=false;v->dragForce=0;if(msg!=WM_CAPTURECHANGED)ReleaseCapture();return 0;
    case WM_MOUSEMOVE:v->move(x,y);return 0;
    case WM_MOUSEWHEEL:v->cam.distance=clamp(v->cam.distance*pow(.9,GET_WHEEL_DELTA_WPARAM(a)/120.),.8,4.);return 0;
    }
    return DefWindowProcW(win,msg,a,b);
}
void Viewer::run(bool resume){
    v=this;
    SetProcessDPIAware();
    WNDCLASSW c={};c.style=CS_OWNDC;c.lpfnWndProc=eventProc;c.hInstance=GetModuleHandle(nullptr);
    c.hCursor=LoadCursor(nullptr,IDC_ARROW);c.lpszClassName=L"LiquidCart";
    RegisterClassW(&c);
    int sw=GetSystemMetrics(SM_CXSCREEN),sh=GetSystemMetrics(SM_CYSCREEN);
    int width=min(1600,sw*4/5),height=min(1040,sh*4/5);
    win=CreateWindowW(c.lpszClassName,L"LiquidMCU   /   MuJoCo 4.0.1   ·   ESP32-P4 三维倒立摆",WS_OVERLAPPEDWINDOW,
        (sw-width)/2,(sh-height)/2,width,height,nullptr,nullptr,c.hInstance,nullptr);
    require(win,"CreateWindow failed");
    ImmAssociateContext(win,nullptr); // shortcuts remain available under a Chinese IME
    dc=GetDC(win);
    PIXELFORMATDESCRIPTOR pf={};pf.nSize=sizeof(pf);pf.nVersion=1;
    pf.dwFlags=PFD_SUPPORT_OPENGL|PFD_DRAW_TO_WINDOW|PFD_DOUBLEBUFFER;pf.iPixelType=PFD_TYPE_RGBA;
    pf.cColorBits=32;pf.cDepthBits=24;pf.cStencilBits=8;
    require(SetPixelFormat(dc,ChoosePixelFormat(dc,&pf),&pf),"OpenGL pixel format error");
    gl=wglCreateContext(dc);require(gl&&wglMakeCurrent(dc,gl),"OpenGL unavailable");
    printf("GPU: %s\n",glGetString(GL_RENDERER));
    home();mjv_defaultOption(&opt);mjv_defaultScene(&scn);mjv_makeScene(p.m,&scn,512);
    mjr_defaultContext(&con);mjr_makeContext(p.m,&con,mjFONTSCALE_150);
    ShowWindow(win,SW_SHOW);
    loop(resume);
}
int main(int argc,char** argv){
    freopen("native.log","w",stdout);setvbuf(stdout,nullptr,_IONBF,0);
    try{
        Viewer viewer;
        viewer.port=argc>1?argv[1]:"COM3";
        const string mode=argc>2?argv[2]:"";
        viewer.p.init(viewer.port);
        if(mode=="--test"){
            viewer.p.start();
            while(viewer.p.train)viewer.p.fragment();
            viewer.p.verify();
        }else viewer.run(mode=="--resume");
    }catch(const exception& e){
        printf("ERROR: %s\n",e.what());
        if(argc<3||string(argv[2])!="--test")MessageBoxA(nullptr,e.what(),"LiquidMCU",MB_ICONERROR);
        return 1;
    }
}
