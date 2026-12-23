in vec3 point;
in vec3 norm;
flat in float dark;
out vec4 color;
uniform vec4 occluders[15];

void main() {
    vec3 n = normalize(norm);
    vec3 v = normalize(eye-point);
    if (dot(v,n)<0.) {
        n = -n;
    }

    float occ = 0.;
    for (int i=0; i<15; ++i) {
        vec4 bound = occluders[i];
        vec3 delta = bound.xyz-point;
        float sq = max(dot(delta,delta),0.0005);
        occ += max(0.,dot(n,delta)) * inversesqrt(sq) * min(1.,bound.w*bound.w/sq);
    }

    float ao = exp(-occ*1.48) * (0.6 + 0.4*smoothstep(-0.03,0.16,point.z));
    float lit = visibility(point+n*0.001,0.0028,0.00038);
    vec3 r = reflect(-v,n);
    float spec = pow(max(0.,dot(r,sun)),26.);
    float fresnel = pow(1.-max(0.,dot(v,n)),4.);
    float softbox = smoothstep(0.79,0.92,r.z);
    float window = smoothstep(0.8,0.95,abs(dot(r.xy,vec2(0.85,-0.526))));
    vec3 tint = mix(vec3(0.52,0.55,0.58),vec3(0.008,0.011,0.018),dark);
    vec3 env = mix(vec3(0.105,0.118,0.135),vec3(0.52,0.635,0.78),n.z*0.5+0.5);
    vec3 key = vec3(1.14,1.04,0.91)*max(0.,dot(n,sun))*lit;
    vec3 edge = vec3(0.68,0.85,1.0)*pow(max(0.,dot(n,normalize(vec3(-0.75,0.85,0.7)))),4.);
    vec3 c = tint*(env*ao+key+edge);
    c += (0.12+0.09*(1.-dark)) * ao * (softbox + 0.85*window);
    c += vec3(1.,0.94,0.87) * lit * spec * 0.66;
    c += (0.028 + 0.74*fresnel)*vec3(0.79,0.9,1.)*ao*max(0.,r.z+0.32);
    c = c/(0.92 + 0.35*c);
    color = vec4(pow(max(c,vec3(0.0)),vec3(0.454545)),1.);
}
