// Shared scalar definitions. HALF, FLOAT, BYTE and STORE resolve device addresses.
if(i>=n) return;
int j=i;
float z=0.0f;
if(mode==1 || mode==12){
    int a=i/768, channel=i%768;
    int py=(a/80)*16+(channel%256)/16, px=(a%80)*16+channel%16;
    int pixel=(py*1280+px)*3+channel/256;
    if(mode==12){
        float f=HALF(x,i);
        WRITE_BYTE(y,pixel,ROUND((CLAMP(f,-1.0f,1.0f)+1.0f)*127.5f));
        return;
    }
    // Fixed 4x OpenCV INTER_LINEAR. Rows are clamped independently.
    int dx=2*px+5,dy=2*(py%960)+5;
    int u=dx%8,v=dy%8,col=dx/8-1,row=dy/8-1;
    int x0=CLAMP(col,0,319)*3+channel/256,x1=CLAMP(col+1,0,319)*3+channel/256;
    int y0=(py/960*240+CLAMP(row,0,239))*960,y1=(py/960*240+CLAMP(row+1,0,239))*960;
    int top=int(BYTE(x,y0+x0))*(8-u)+int(BYTE(x,y0+x1))*u;
    int bottom=int(BYTE(x,y1+x0))*(8-u)+int(BYTE(x,y1+x1))*u;
    int value=((top*(8-v)/16+bottom*v/16+2)/4);
    z=float(value)/127.5f-1.0f;
}else if(mode==2){
    int row=i/(36*w)+s, u=(i/w)%36;
    int stride=w==768?1:2, ow=80/stride, oh=60/stride;
    int a=row/(ow*oh)*2+u/9-t;
    int py=(row/ow%oh)*stride+u/3%3-1, px=(row%ow)*stride+u%3-1;
    if(px>=0&&px<80&&py>=0&&py<60)
        z=HALF(x,((MAX(0,a)*60+py)*80+px)*w+i%w);
}else if(mode==3||mode==7){
    int a=i/48, r=a/4;
    int p=((r/40*2+a%4/2)*80+(r%40)*2+a%2)*48+i%48;
    if(mode==3) z=FLOAT(x,p);
    else {
        j=p;
        z=FLOAT(b,p)-HALF(x,i);
        STORE(c,i,z);
    }
}else if(mode==4){
    z=HALF(y,i)+HALF(x,i)*(w==0?1.0f:HALF(b,i%w));
}else if(mode==5){
    int h=i*2, u=h/(s*w)*w+h%w;
    float re=HALF(x,h), im=HALF(x,h+1), co=FLOAT(b,u), si=FLOAT(b,u+1);
    STORE(y,h,re*co-im*si);
    STORE(y,h+1,im*co+re*si);
    return;
}else if(mode==6){
    float a=HALF(x,i);
    z=a*0.5f*(1.0f+TANH(0.7978845608f*a*(1.0f+0.044715f*a*a)));
}else if(mode==8){
    z=HALF(x,i)*HALF(b,i%48)+HALF(c,i%48);
}else if(mode==9){
    float a=HALF(x,i);
    z=a/(1.0f+EXP(-a))*(PRESENT(b)?HALF(b,i):1.0f);
}else if(mode==10){
    int a=i/w;
    z=HALF(x,((s!=0?0:a%4)*4800+a/4)*w+i%w);
}else if(mode==11){
    int a=i/w;
    z=HALF(x,(a%4800*4+a/4800)*w+i%w)+HALF(b,i);
}
STORE(y,j,z);
