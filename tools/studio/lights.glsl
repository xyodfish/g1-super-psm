uniform vec3 sun;
uniform vec3 eye;
uniform mat4 lightSpace;
uniform sampler2D depthMap;
uniform sampler2DShadow filtered;
const float tau = 6.2831853;

// Approximate a large softbox by filtering the visible fraction of the key light.
float visibility(vec3 p, float radius, float bias) {
    vec3 uv = (lightSpace * vec4(p, 1)).xyz * 0.5 + 0.5;
    if (max(abs(uv.x-0.5),abs(uv.y-0.5)) > 0.48) {
        return 1.;
    }

    float blocked = 0.;
    float dist = 0.;
    vec2 dir = vec2(0.74,0.673);
    mat2 spin = mat2(-0.73737,0.67549,-0.67549,-0.73737);
    for (int i=0;i<12;++i) {
        dir = spin * dir;
        float z = texture(depthMap, uv.xy + dir * sqrt(float(i)) * radius * 0.33).r;
        if (z < uv.z-bias) {
            dist += uv.z-z;
            blocked += 1.;
        }

    }

    if (blocked == 0.) {
        return 1.;
    }

    float width = 0.00065 + min(radius, 0.15 * dist / blocked);
    float sum = 0.;
    for (int i=0;i<32;++i) {
        dir = spin * dir;
        vec2 offset = dir * sqrt(float(i)+0.5) * width * 0.17678;
        sum += texture(filtered, vec3(uv.xy + offset, uv.z-bias));
    }

    return sum/32.;
}
