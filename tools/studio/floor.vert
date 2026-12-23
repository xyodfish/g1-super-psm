#version 330
out vec3 ray;
uniform mat4 inverseCamera;
uniform vec3 eye;
void main() {
    vec2 s = vec2(gl_VertexID == 1 ? 3. : -1.,gl_VertexID == 2 ? 3. : -1.);
    vec4 w = inverseCamera * vec4(s,0.,1.);
    ray = w.xyz/w.w-eye;
    gl_Position = vec4(s,1.,1.);
}
