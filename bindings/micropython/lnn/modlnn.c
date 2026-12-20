// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

#include "py/runtime.h"
#include "py/objlist.h"
#include "lnn.h"

#if !MICROPY_PY_BUILTINS_FLOAT
#error "lnn needs MicroPython floating point support"
#endif

typedef struct {
    mp_obj_base_t base;
    mp_obj_t blob; // GC root for immutable bytes
    lnn_info_t shape;
    size_t count; // expanded only when training is enabled
    float buf[]; // workspace, input, output
} network_t;

static void check_lnn(int32_t rc) {
    if (rc != LNN_OK) {
        mp_raise_msg_varg(&mp_type_ValueError, MP_ERROR_TEXT("lnn error %d"), (int)rc);
    }
}

static mp_obj_t network_new(const mp_obj_type_t *type, size_t n_args,
                            size_t n_kw, const mp_obj_t *args) {
    mp_arg_check_num(n_args, n_kw, 1, 2, false);
    if (!mp_obj_is_type(args[0], &mp_type_bytes)) {
        mp_raise_TypeError(MP_ERROR_TEXT("expected model bytes"));
    }
    size_t len;
    const uint8_t *data = (const uint8_t *)mp_obj_str_get_data(args[0], &len);
    lnn_info_t s;
    check_lnn(lnn_info(data, len, &s));
    bool online = n_args == 2 && mp_obj_is_true(args[1]);
    size_t count = online ? LNN_ONLINE_FLOATS(s.workspace,s.hidden,s.outputs) : s.workspace;
    network_t *net = mp_obj_malloc_var(network_t, buf, float,
                                      count + s.inputs + s.outputs, type);
    net->count = count;
    net->blob = args[0];
    net->shape = s;
    check_lnn(online ? lnn_online_init(data, len, net->buf, count) : lnn_reset(net->buf, count));
    return MP_OBJ_FROM_PTR(net);
}

static mp_obj_t network_reset(mp_obj_t self) {
    network_t *net = MP_OBJ_TO_PTR(self);
    check_lnn(lnn_reset(net->buf, net->shape.workspace + (net->count > net->shape.workspace)));
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_1(reset_obj, network_reset);

static mp_obj_t network_shape(mp_obj_t self) {
    network_t *net = MP_OBJ_TO_PTR(self);
    mp_obj_t dims[] = {MP_OBJ_NEW_SMALL_INT(net->shape.inputs),
                       MP_OBJ_NEW_SMALL_INT(net->shape.hidden),
                       MP_OBJ_NEW_SMALL_INT(net->shape.outputs)};
    return mp_obj_new_tuple(3, dims);
}
static MP_DEFINE_CONST_FUN_OBJ_1(shape_obj, network_shape);

static void run_step(network_t *net, const float *x, float dt, float *y) {
    size_t len;
    const uint8_t *data = (const uint8_t *)mp_obj_str_get_data(net->blob, &len);
    int32_t (*step)(const uint8_t *, size_t, float *, size_t, const float *, size_t, float, float *, size_t)
        = net->count > net->shape.workspace ? lnn_online_step : lnn_step;
    check_lnn(step(data, len, net->buf, net->count,
                       x, net->shape.inputs, dt, y, net->shape.outputs));
}

static mp_obj_t network_step(mp_obj_t self, mp_obj_t inputs, mp_obj_t dt) {
    network_t *net = MP_OBJ_TO_PTR(self);
    float seconds = (float)mp_obj_get_float(dt);
    mp_obj_t *items;
    mp_obj_get_array_fixed_n(inputs, net->shape.inputs, &items);
    float *x = net->buf + net->count;
    float *y = x + net->shape.inputs;
    for (size_t i = 0; i < net->shape.inputs; ++i) {
        x[i] = (float)mp_obj_get_float(items[i]);
    }
    mp_obj_list_t *result = MP_OBJ_TO_PTR(mp_obj_new_list(net->shape.outputs, NULL));
    run_step(net, x, seconds, y);
    for (size_t i = 0; i < net->shape.outputs; ++i) {
        result->items[i] = mp_obj_new_float((mp_float_t)y[i]);
    }
    return MP_OBJ_FROM_PTR(result);
}
static MP_DEFINE_CONST_FUN_OBJ_3(step_obj, network_step);

static mp_obj_t network_step_into(size_t n_args, const mp_obj_t *args) {
    (void)n_args;
    network_t *net = MP_OBJ_TO_PTR(args[0]);
    float dt = (float)mp_obj_get_float(args[2]);
    mp_buffer_info_t x, y;
    mp_get_buffer_raise(args[1], &x, MP_BUFFER_READ);
    mp_get_buffer_raise(args[3], &y, MP_BUFFER_WRITE);
    if (x.typecode != 'f' || y.typecode != 'f' ||
        x.len != sizeof(float)*net->shape.inputs || y.len != sizeof(float)*net->shape.outputs) {
        mp_raise_ValueError(MP_ERROR_TEXT("expected matching float arrays"));
    }
    run_step(net, x.buf, dt, y.buf);
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(step_into_obj, 4, 4, network_step_into);

static mp_obj_t network_learn(mp_obj_t self, mp_obj_t labels, mp_obj_t rate) {
    network_t *net = MP_OBJ_TO_PTR(self);
    size_t len;
    const uint8_t *data = (const uint8_t *)mp_obj_str_get_data(net->blob, &len);
    mp_obj_t *items;
    mp_obj_get_array_fixed_n(labels, net->shape.outputs, &items);
    float *target = net->buf + net->count + net->shape.inputs;
    for (size_t i=0; i<net->shape.outputs; i++) target[i]=(float)mp_obj_get_float(items[i]);
    float loss;
    check_lnn(lnn_learn(data,len,net->buf,net->count,target,net->shape.outputs,
                        (float)mp_obj_get_float(rate),&loss));
    return mp_obj_new_float((mp_float_t)loss);
}
static MP_DEFINE_CONST_FUN_OBJ_3(learn_obj, network_learn);

static mp_obj_t network_restart(mp_obj_t self) {
    network_t *net = MP_OBJ_TO_PTR(self);
    if (net->count == net->shape.workspace) return network_reset(self);
    size_t len;
    const uint8_t *data = (const uint8_t *)mp_obj_str_get_data(net->blob, &len);
    check_lnn(lnn_online_init(data, len, net->buf, net->count));
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_1(restart_obj, network_restart);

static const mp_rom_map_elem_t methods_table[] = {
    { MP_ROM_QSTR(MP_QSTR_learn), MP_ROM_PTR(&learn_obj) },
    { MP_ROM_QSTR(MP_QSTR_restart), MP_ROM_PTR(&restart_obj) },
    { MP_ROM_QSTR(MP_QSTR_reset), MP_ROM_PTR(&reset_obj) },
    { MP_ROM_QSTR(MP_QSTR_shape), MP_ROM_PTR(&shape_obj) },
    { MP_ROM_QSTR(MP_QSTR_step), MP_ROM_PTR(&step_obj) },
    { MP_ROM_QSTR(MP_QSTR_step_into), MP_ROM_PTR(&step_into_obj) },
};
static MP_DEFINE_CONST_DICT(methods, methods_table);
static MP_DEFINE_CONST_OBJ_TYPE(network_type, MP_QSTR_Network, MP_TYPE_FLAG_NONE,
    make_new, network_new, locals_dict, &methods);

static mp_buffer_info_t floats_buf(mp_obj_t obj, int flags) {
    mp_buffer_info_t b;
    mp_get_buffer_raise(obj, &b, flags);
    if (b.typecode != 'f' || b.len % sizeof(float))
        mp_raise_TypeError(MP_ERROR_TEXT("expected array('f')"));
    return b;
}

static mp_obj_t train_size(mp_obj_t blob, mp_obj_t steps) {
    mp_buffer_info_t b;
    mp_get_buffer_raise(blob,&b,MP_BUFFER_READ);
    size_t n;
    check_lnn(lnn_cfc_train_size(b.buf,b.len,mp_obj_get_int(steps),&n));
    return mp_obj_new_int_from_uint(n);
}
static MP_DEFINE_CONST_FUN_OBJ_2(train_size_obj,train_size);

static mp_obj_t backward(size_t argc,const mp_obj_t *args) {
    (void)argc;
    int mode=mp_obj_is_true(args[5]) ? LNN_UPSTREAM : LNN_SQUARED;
    mp_buffer_info_t b;
    mp_get_buffer_raise(args[0],&b,MP_BUFFER_READ);
    mp_buffer_info_t x=floats_buf(args[1],MP_BUFFER_READ);
    mp_buffer_info_t dt=floats_buf(args[2],MP_BUFFER_READ);
    mp_buffer_info_t y=floats_buf(args[3],MP_BUFFER_READ);
    mp_buffer_info_t work=floats_buf(args[4],MP_BUFFER_WRITE);
    float loss;
    check_lnn(lnn_cfc_backward(b.buf,b.len,x.buf,x.len/4,dt.buf,dt.len/4,
        y.buf,y.len/4,mode,work.buf,work.len/4,&loss));
    return mp_obj_new_float(loss);
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(backward_obj,6,6,backward);

static mp_obj_t apply_gradient(mp_obj_t blob,mp_obj_t work,mp_obj_t rate) {
    float lr=(float)mp_obj_get_float(rate);
    mp_buffer_info_t b;
    mp_get_buffer_raise(blob,&b,MP_BUFFER_WRITE);
    mp_buffer_info_t g=floats_buf(work,MP_BUFFER_READ);
    if(b.len<12 || g.len<b.len-12) mp_raise_ValueError(MP_ERROR_TEXT("short gradient"));
    check_lnn(lnn_cfc_apply(b.buf,b.len,g.buf,(b.len-12)/4,lr));
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_3(apply_obj,apply_gradient);

static lnn_config_t window_config(mp_obj_t obj) {
    mp_obj_t *v;
    mp_obj_get_array_fixed_n(obj,4,&v);
    mp_int_t scope=mp_obj_get_int(v[0]), opt=mp_obj_get_int(v[1]);
    if (scope<0 || scope>3 || opt<0 || opt>2)
        mp_raise_ValueError(MP_ERROR_TEXT("bad training config"));
    lnn_config_t cfg={(uint32_t)scope,(uint32_t)opt,mp_obj_is_true(v[2]),
                      (float)mp_obj_get_float(v[3])};
    return cfg;
}

static mp_obj_t window_size(mp_obj_t blob,mp_obj_t steps,mp_obj_t config) {
    lnn_config_t cfg=window_config(config);
    mp_int_t t=mp_obj_get_int(steps);
    mp_buffer_info_t b;
    mp_get_buffer_raise(blob,&b,MP_BUFFER_READ);
    lnn_window_size_t s;
    check_lnn(lnn_cfc_window_size(b.buf,b.len,t,cfg,&s));
    mp_obj_t values[]={mp_obj_new_int_from_uint(s.scratch),
        mp_obj_new_int_from_uint(s.persistent),mp_obj_new_int_from_uint(s.parameters)};
    return mp_obj_new_tuple(3,values);
}
static MP_DEFINE_CONST_FUN_OBJ_3(window_size_obj,window_size);

static mp_obj_t train_window(size_t argc,const mp_obj_t *args) {
    (void)argc;
    lnn_config_t cfg=window_config(args[6]);
    float lr=(float)mp_obj_get_float(args[7]);
    int mode=mp_obj_is_true(args[8]) ? LNN_UPSTREAM : LNN_SQUARED;
    mp_buffer_info_t b;
    mp_get_buffer_raise(args[0],&b,MP_BUFFER_WRITE);
    mp_buffer_info_t x=floats_buf(args[1],MP_BUFFER_READ);
    mp_buffer_info_t dt=floats_buf(args[2],MP_BUFFER_READ);
    mp_buffer_info_t y=floats_buf(args[3],MP_BUFFER_READ);
    mp_buffer_info_t state=floats_buf(args[4],MP_BUFFER_WRITE);
    mp_buffer_info_t work=floats_buf(args[5],MP_BUFFER_WRITE);
    float loss;
    check_lnn(lnn_cfc_train_window(b.buf,b.len,x.buf,x.len/4,dt.buf,dt.len/4,
        y.buf,y.len/4,mode,cfg,lr,state.buf,state.len/4,work.buf,work.len/4,&loss));
    return mp_obj_new_float(loss);
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(train_window_obj,9,9,train_window);

static lnn_ac_config_t ac_config(mp_obj_t obj) {
    mp_obj_t *v;
    mp_obj_get_array_fixed_n(obj,3,&v);
    lnn_ac_config_t cfg={window_config(v[0]), (float)mp_obj_get_float(v[1]),mp_obj_is_true(v[2])};
    return cfg;
}
static mp_obj_t ac_size(mp_obj_t blob,mp_obj_t steps,mp_obj_t config) {
    lnn_ac_config_t cfg=ac_config(config);
    mp_int_t t=mp_obj_get_int(steps);
    mp_buffer_info_t b;
    mp_get_buffer_raise(blob,&b,MP_BUFFER_READ);
    lnn_ac_size_t s;
    check_lnn(lnn_ac_size(b.buf,b.len,t,cfg,&s));
    mp_obj_t values[]={mp_obj_new_int_from_uint(s.row),mp_obj_new_int_from_uint(s.critic),
        mp_obj_new_int_from_uint(s.persistent),mp_obj_new_int_from_uint(s.scratch)};
    return mp_obj_new_tuple(4,values);
}
static MP_DEFINE_CONST_FUN_OBJ_3(ac_size_obj,ac_size);

static mp_obj_t ac_train(size_t argc,const mp_obj_t *args) {
    (void)argc;
    lnn_ac_config_t cfg=ac_config(args[6]);
    float lr=(float)mp_obj_get_float(args[7]);
    mp_buffer_info_t b;
    mp_get_buffer_raise(args[0],&b,MP_BUFFER_WRITE);
    mp_buffer_info_t rows=floats_buf(args[1],MP_BUFFER_READ);
    mp_buffer_info_t dt=floats_buf(args[2],MP_BUFFER_READ);
    mp_buffer_info_t q=floats_buf(args[3],MP_BUFFER_WRITE);
    mp_buffer_info_t state=floats_buf(args[4],MP_BUFFER_WRITE);
    mp_buffer_info_t work=floats_buf(args[5],MP_BUFFER_WRITE);
    float loss;
    check_lnn(lnn_ac_train(b.buf,b.len,rows.buf,rows.len/4,dt.buf,dt.len/4,
        cfg,lr,q.buf,q.len/4,state.buf,state.len/4,work.buf,work.len/4,&loss));
    return mp_obj_new_float(loss);
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(ac_train_obj,8,8,ac_train);

static mp_obj_t ac_explore(size_t argc,const mp_obj_t *args) {
    (void)argc;
    uint32_t seed=(uint32_t)mp_obj_get_int_truncated(args[0]);
    float radius=(float)mp_obj_get_float(args[2]);
    mp_buffer_info_t mean=floats_buf(args[1],MP_BUFFER_READ);
    mp_buffer_info_t out=floats_buf(args[3],MP_BUFFER_WRITE);
    if(out.len!=mean.len)mp_raise_ValueError(MP_ERROR_TEXT("action length mismatch"));
    check_lnn(lnn_ac_explore(&seed,mean.buf,mean.len/4,radius,out.buf));
    return mp_obj_new_int_from_uint(seed);
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(ac_explore_obj,4,4,ac_explore);

static const mp_rom_map_elem_t globals_table[] = {
    { MP_ROM_QSTR(MP_QSTR_ac_size), MP_ROM_PTR(&ac_size_obj) },
    { MP_ROM_QSTR(MP_QSTR_ac_train), MP_ROM_PTR(&ac_train_obj) },
    { MP_ROM_QSTR(MP_QSTR_ac_explore), MP_ROM_PTR(&ac_explore_obj) },
    { MP_ROM_QSTR(MP_QSTR_cfc_window_size), MP_ROM_PTR(&window_size_obj) },
    { MP_ROM_QSTR(MP_QSTR_cfc_train_window), MP_ROM_PTR(&train_window_obj) },
    { MP_ROM_QSTR(MP_QSTR_cfc_train_size), MP_ROM_PTR(&train_size_obj) },
    { MP_ROM_QSTR(MP_QSTR_cfc_backward), MP_ROM_PTR(&backward_obj) },
    { MP_ROM_QSTR(MP_QSTR_cfc_apply), MP_ROM_PTR(&apply_obj) },
    { MP_ROM_QSTR(MP_QSTR___name__), MP_ROM_QSTR(MP_QSTR_lnn) },
    { MP_ROM_QSTR(MP_QSTR_Network), MP_ROM_PTR(&network_type) },
};
static MP_DEFINE_CONST_DICT(lnn_globals, globals_table);
const mp_obj_module_t lnn_module = {
    .base = { &mp_type_module },
    .globals = (mp_obj_dict_t *)&lnn_globals,
};
MP_REGISTER_MODULE(MP_QSTR_lnn, lnn_module);
