#pragma once
#include <GL/gl.h>
#include <cwchar>
constexpr COLORREF navy=RGB(13,27,41), ice=RGB(233,246,250), mint=RGB(90,237,206);
constexpr COLORREF dim=RGB(157,185,200),hot=RGB(255,162,76),lineColor=RGB(43,67,82);
struct Strip {
    HDC dc=nullptr;
    HBITMAP bmp=nullptr;
    HGDIOBJ old=nullptr;
    void* pixels=nullptr;
    int w=0,h=0;
    double scale=1;
    void release(){
        if(dc){SelectObject(dc,old);DeleteObject(bmp);DeleteDC(dc);dc=nullptr;}
    }
    ~Strip(){release();}
    void rect(int x,int y,int width,int height,COLORREF c,int r=0){
        HBRUSH brush=CreateSolidBrush(c);
        HGDIOBJ prev=SelectObject(dc,brush);
        SelectObject(dc,GetStockObject(NULL_PEN));
        RoundRect(dc,x,y,x+width+1,y+height+1,r*2,r*2);
        SelectObject(dc,prev);DeleteObject(brush);
    }
    void begin(int width,int height,double s){
        scale=s;
        if(w!=width||h!=height){
            release();w=width;h=height;
            BITMAPINFO info={};auto& hdr=info.bmiHeader;
            hdr.biSize=sizeof(hdr);hdr.biWidth=w;hdr.biHeight=h;hdr.biPlanes=1;
            hdr.biBitCount=32;hdr.biCompression=BI_RGB;
            dc=CreateCompatibleDC(nullptr);
            bmp=CreateDIBSection(dc,&info,DIB_RGB_COLORS,&pixels,nullptr,0);
            require(bmp,"HUD allocation failed");old=SelectObject(dc,bmp);
            SetBkMode(dc,TRANSPARENT);
        }
        rect(0,0,w,h,navy);
    }
    void text(int x,int y,int px,const wstring& t,COLORREF c=ice,bool bold=false,bool center=false){
        auto font=CreateFontW(-int(px*scale+.5),0,0,0,bold?FW_BOLD:FW_NORMAL,0,0,0,DEFAULT_CHARSET,
            OUT_DEFAULT_PRECIS,CLIP_DEFAULT_PRECIS,ANTIALIASED_QUALITY,DEFAULT_PITCH,L"Microsoft YaHei UI");
        auto save=SelectObject(dc,font);SetTextColor(dc,c);
        RECT dest={center?x-w:x,y-40,center?x+w:w,y+40};
        DrawTextW(dc,t.c_str(),-1,&dest,DT_SINGLELINE|DT_VCENTER|DT_NOPREFIX|(center?DT_CENTER:DT_LEFT));
        SelectObject(dc,save);DeleteObject(font);
    }
    void blit(int bottom,int totalHeight){
        GdiFlush();
        glPushAttrib(GL_ALL_ATTRIB_BITS);
        glDisable(GL_DEPTH_TEST);glDisable(GL_LIGHTING);glDisable(GL_BLEND);glDisable(GL_SCISSOR_TEST);
        glDisable(GL_TEXTURE_2D);glDisable(GL_FOG);glDisable(GL_ALPHA_TEST);
        glViewport(0,0,w,totalHeight);
        glMatrixMode(GL_PROJECTION);glPushMatrix();glLoadIdentity();glOrtho(0,w,0,totalHeight,-1,1);
        glMatrixMode(GL_MODELVIEW);glPushMatrix();glLoadIdentity();
        glRasterPos2i(0,bottom);glPixelZoom(1,1);
        glDrawPixels(w,h,0x80E1,GL_UNSIGNED_BYTE,pixels); // Windows BGRA
        glPopMatrix();glMatrixMode(GL_PROJECTION);glPopMatrix();glMatrixMode(GL_MODELVIEW);
        glPopAttrib();
    }
};
wstring value(double x,const wchar_t* fmt){
    if(abs(x)<.005)x=0;
    wchar_t s[80]={};swprintf(s,80,fmt,x);return s;
}
