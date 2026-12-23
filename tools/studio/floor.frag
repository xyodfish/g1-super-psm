in vec3 ray;
out vec4 color;
uniform vec3 foot[2];
uniform vec2 center;
uniform sampler2D marks;
uniform float stop;
uniform float frame;
uniform vec2 focus;
uniform vec2 screen;
uniform sampler2D reflected;

float grid(float u,float w) {
    float gap = max(fwidth(u),0.0001);
    return (1.0-smoothstep(w-gap*0.5,w+gap*0.5,abs(fract(u+0.5)-0.5)))*min(1.,w*2./gap);
}

float radial(vec2 p) {
    return exp(-dot(p,p));
}

void main() {
    vec3 d = normalize(ray);
    vec2 uv = gl_FragCoord.xy/screen;
    float t = eye.z/max(-d.z,0.0001);
    vec2 p = eye.xy + d.xy*t;
    vec3 sky = mix(vec3(0.846,0.876,0.912),vec3(0.615,0.68,0.755),smoothstep(-0.075,0.41,d.z));
    float fog = smoothstep(4.,13.,t);
    vec3 c = vec3(0.762,0.78,0.793);
    float pane = dot(p,vec2(0.57,0.82));
    float beam = smoothstep(0.19,0.54,cos(pane*1.1-1.8));
    c += vec3(0.106,0.092,0.074)*beam;
    c += vec3(0.032)*cos(dot(p,vec2(-0.6,0.4)));
    float slab = max(grid(p.x*0.5,0.0011),grid(p.y*0.5,0.0011));
    c -= 0.125*slab;
    float crossMark = max(grid(p.x,0.003)*grid(p.y,0.037),grid(p.y,0.003)*grid(p.x,0.037));
    c -= crossMark*0.44;
    float ruler = max(grid(p.x*10.,0.014)*grid(p.y*0.5+0.36,0.007),grid(p.x,0.003)*grid(p.y*0.5+0.36,0.02));
    c -= ruler * 0.29;
    vec2 trail = texture(marks,(p+vec2(2.,2.))/vec2(16.,8.)).rg;
    float aa = min(0.009,0.6*fwidth(trail.y));
    float ribbon = 1.-smoothstep(0.02-aa,0.02+aa,abs(trail.y));
    float pin = 1.-smoothstep(0.005-aa,0.005+aa,abs(trail.y+0.056));
    vec3 ink = (trail.x>340. && trail.x<720.) ? vec3(0.012,0.54,0.775) : vec3(1.,0.284,0.05);
    float clear = 1. - 0.88*(1.-smoothstep(0.205,0.38,uv.x))*smoothstep(0.45,0.55,uv.y)*focus.y;
    clear *= 1. - (1.-smoothstep(0.37,0.54,uv.x))*smoothstep(0.20,0.3,uv.y)*focus.x;
    c = mix(c,ink,smoothstep(30.,96.,trail.x)*clear*(1.-smoothstep(frame-1.,frame,trail.x))*max(ribbon,0.86*pin));
    float ring = abs(length(p-center)-mix(0.60,0.36,stop));
    c = mix(c,vec3(1.,0.265,0.065),stop*(1.-smoothstep(0.008,0.015,ring)));
    float shade=visibility(vec3(p,0.),0.027,0.00065);
    c *= mix(vec3(0.665,0.719,0.79),vec3(1.),shade);
    float ao = 0.12*radial((p-center)*vec2(1.8,1.8));
    for (int i=0;i<2;++i) {
        vec2 z = p-foot[i].xy;
        float h = max(foot[i].z-0.035,0.);
        ao += 0.44*radial(z/(0.105+h))*exp(-16.*h)+0.17*radial(z/(0.19+h))*exp(-9.*h);
    }

    c *= (1.-min(ao,0.72));
    vec4 refl = textureLod(reflected,uv,clamp(2.+3.*distance(center,p),2.,6.));
    c = c*(1.-0.14*refl.a)+refl.rgb*0.14;
    c = mix(c,sky,fog);
    c = mix(c,vec3(0.976,0.977,0.976),0.66*(1.-smoothstep(0.,0.49,uv.x))*focus.x);
    c -= 0.05*dot(uv-0.5,uv-0.5);
    color = vec4(c,1.);
}
