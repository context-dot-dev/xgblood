#include <Python.h>
#include "inference.h"

static int borrow(PyObject *obj, Py_buffer *view, int writable, int slots) {
    int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0);
    if (PyObject_GetBuffer(obj, view, flags) < 0) return 0;
    const char *fmt = view->format;
    if (!fmt) {
        PyErr_SetString(PyExc_TypeError, "Expected typed buffers");
        return 0;
    }
    if (*fmt == '@') ++fmt;
    int valid = slots ? ((*fmt == 'L' || *fmt == 'Q') && view->itemsize == sizeof(xgblood_Slot))
                      : (*fmt == 'f' && view->itemsize == sizeof(float));
    if (!valid || fmt[1] || (uintptr_t)view->buf % (slots ? _Alignof(xgblood_Slot) : _Alignof(float))) {
        PyErr_SetString(PyExc_TypeError, "Expected aligned native uint64 slots and float32 data");
        return 0;
    }
    return 1;
}

static int overlaps(const Py_buffer *a, const Py_buffer *b) {
    if (!a->len || !b->len) return 0;
    uintptr_t x = (uintptr_t)a->buf, y = (uintptr_t)b->buf;
    return x <= y ? y - x < (uintptr_t)a->len : x - y < (uintptr_t)b->len;
}

static PyObject *score(PyObject *Py_UNUSED(self), PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 8) {
        PyErr_SetString(PyExc_TypeError, "score expects eight arguments");
        return NULL;
    }
    Py_ssize_t cols = PyLong_AsSsize_t(args[2]);
    if (cols == -1 && PyErr_Occurred()) return NULL;
    long threads = PyLong_AsLong(args[3]);
    if (threads == -1 && PyErr_Occurred()) return NULL;
    long objective = PyLong_AsLong(args[4]);
    if (objective == -1 && PyErr_Occurred()) return NULL;
    int margin = PyObject_IsTrue(args[7]);
    if (margin < 0) return NULL;
    PyObject *result = NULL;
    Py_buffer slots = {0}, base = {0}, x = {0}, out = {0};
    if (!borrow(args[0], &slots, 0, 1) || !borrow(args[1], &base, 0, 0) ||
        !borrow(args[5], &x, 0, 0) || !borrow(args[6], &out, 1, 0))
        goto done;
    if (cols < 1 || threads < 1 || threads > 4096 || objective < 0 || objective > 7 ||
        slots.ndim != 1 || !slots.len || base.ndim != 1 || !base.len ||
        x.ndim != 2 || x.shape[1] != cols ||
        !((out.ndim == 1 && base.shape[0] == 1) ||
          (out.ndim == 2 && out.shape[1] == base.shape[0])) ||
        out.shape[0] != x.shape[0] || overlaps(&out, &slots) ||
        overlaps(&out, &base) || overlaps(&out, &x)) {
        PyErr_SetString(PyExc_ValueError, "Invalid prediction arguments or overlapping output");
        goto done;
    }
    int32_t status;
    Py_BEGIN_ALLOW_THREADS
    status = xgb_score(slots.buf, slots.len / sizeof(xgblood_Slot), base.buf, base.len / sizeof(float),
                       cols, threads, objective, x.buf, x.len / sizeof(float),
                       out.buf, out.len / sizeof(float), margin);
    Py_END_ALLOW_THREADS
    result = PyLong_FromLong(status);
done:
    PyBuffer_Release(&out);
    PyBuffer_Release(&x);
    PyBuffer_Release(&base);
    PyBuffer_Release(&slots);
    return result;
}

static PyMethodDef methods[] = {
    {"score", (PyCFunction)(void (*)(void))score, METH_FASTCALL, NULL},
    {0}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, .m_name = "_arrays", .m_size = 0, .m_methods = methods
};

PyMODINIT_FUNC PyInit__arrays(void) {
    return PyModule_Create(&module);
}
