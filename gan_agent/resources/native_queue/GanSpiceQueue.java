import java.lang.instrument.ClassFileTransformer;
import java.lang.instrument.Instrumentation;
import java.security.ProtectionDomain;
import org.objectweb.asm.ClassReader;
import org.objectweb.asm.ClassVisitor;
import org.objectweb.asm.ClassWriter;
import org.objectweb.asm.Label;
import org.objectweb.asm.MethodVisitor;
import org.objectweb.asm.Opcodes;

public final class GanSpiceQueue implements ClassFileTransformer {
    private static final String TARGET = "com/platformda/simulate/DistributedJobExecutor";
    private static final String GROUP = "com/platformda/simulate/api/JobGroup";

    public static void premain(String arguments, Instrumentation instrumentation) {
        try {
            instrumentation.appendToBootstrapClassLoaderSearch(new java.util.jar.JarFile(arguments));
        } catch (java.io.IOException error) {
            throw new IllegalStateException("Cannot load native cancellation control", error);
        }
        instrumentation.addTransformer(new GanSpiceQueue());
        instrumentation.addTransformer(new GanNativeStop());
    }

    @Override
    public byte[] transform(ClassLoader loader, String name, Class<?> type,
                            ProtectionDomain domain, byte[] original) {
        if (!TARGET.equals(name)) return null;
        ClassReader reader = new ClassReader(original);
        ClassWriter writer = new ClassWriter(ClassWriter.COMPUTE_MAXS);
        int[] replaced = {0};
        reader.accept(new ClassVisitor(Opcodes.ASM9, writer) {
            @Override
            public MethodVisitor visitMethod(int access, String method, String descriptor,
                                             String signature, String[] exceptions) {
                MethodVisitor output = super.visitMethod(access, method, descriptor, signature, exceptions);
                if (!method.equals("addJobGroup") || !descriptor.equals("(L" + GROUP + ";)V")) {
                    return output;
                }
                replaced[0]++;
                output.visitCode();
                Label ordinary = new Label();
                // 仅展开原生优化生成的独立任务组，其余厂商工作流保持原调度。
                output.visitVarInsn(Opcodes.ALOAD, 0);
                output.visitMethodInsn(Opcodes.INVOKEVIRTUAL, "java/lang/Object", "getClass", "()Ljava/lang/Class;", false);
                output.visitMethodInsn(Opcodes.INVOKEVIRTUAL, "java/lang/Class", "getName", "()Ljava/lang/String;", false);
                output.visitLdcInsn("com.platformda.simulate.pei.PeiDistributedExecutor");
                output.visitMethodInsn(Opcodes.INVOKEVIRTUAL, "java/lang/String", "equals", "(Ljava/lang/Object;)Z", false);
                output.visitJumpInsn(Opcodes.IFEQ, ordinary);
                output.visitVarInsn(Opcodes.ALOAD, 1);
                output.visitMethodInsn(Opcodes.INVOKEVIRTUAL, GROUP, "getName", "()Ljava/lang/String;", false);
                output.visitLdcInsn("OptThread");
                output.visitMethodInsn(Opcodes.INVOKEVIRTUAL, "java/lang/String", "startsWith", "(Ljava/lang/String;)Z", false);
                output.visitJumpInsn(Opcodes.IFEQ, ordinary);
                // 原Job和回调身份不变，进入厂商已有的四worker动态领取队列。
                output.visitVarInsn(Opcodes.ALOAD, 0);
                output.visitFieldInsn(Opcodes.GETFIELD, TARGET, "jobs", "Ljava/util/List;");
                output.visitVarInsn(Opcodes.ALOAD, 1);
                output.visitMethodInsn(Opcodes.INVOKEVIRTUAL, GROUP, "getJobs", "()Ljava/util/List;", false);
                output.visitMethodInsn(Opcodes.INVOKEINTERFACE, "java/util/List", "addAll", "(Ljava/util/Collection;)Z", true);
                output.visitInsn(Opcodes.POP);
                output.visitLdcInsn("gan.spice.queue.max_group_tasks");
                output.visitLdcInsn("gan.spice.queue.max_group_tasks");
                output.visitLdcInsn("0");
                output.visitMethodInsn(Opcodes.INVOKESTATIC, "java/lang/System", "getProperty", "(Ljava/lang/String;Ljava/lang/String;)Ljava/lang/String;", false);
                output.visitMethodInsn(Opcodes.INVOKESTATIC, "java/lang/Integer", "parseInt", "(Ljava/lang/String;)I", false);
                output.visitVarInsn(Opcodes.ALOAD, 1);
                output.visitMethodInsn(Opcodes.INVOKEVIRTUAL, GROUP, "getJobNumber", "()I", false);
                output.visitMethodInsn(Opcodes.INVOKESTATIC, "java/lang/Math", "max", "(II)I", false);
                output.visitMethodInsn(Opcodes.INVOKESTATIC, "java/lang/Integer", "toString", "(I)Ljava/lang/String;", false);
                output.visitMethodInsn(Opcodes.INVOKESTATIC, "java/lang/System", "setProperty", "(Ljava/lang/String;Ljava/lang/String;)Ljava/lang/String;", false);
                output.visitInsn(Opcodes.POP);
                output.visitInsn(Opcodes.RETURN);
                output.visitLabel(ordinary);
                output.visitFrame(Opcodes.F_SAME, 0, null, 0, null);
                output.visitVarInsn(Opcodes.ALOAD, 0);
                output.visitFieldInsn(Opcodes.GETFIELD, TARGET, "jobGroups", "Ljava/util/List;");
                output.visitVarInsn(Opcodes.ALOAD, 1);
                output.visitMethodInsn(Opcodes.INVOKEINTERFACE, "java/util/List", "add", "(Ljava/lang/Object;)Z", true);
                output.visitInsn(Opcodes.POP);
                output.visitInsn(Opcodes.RETURN);
                output.visitMaxs(0, 0);
                output.visitEnd();
                return null;
            }
        }, 0);
        if (replaced[0] != 1) throw new IllegalStateException("Unsupported native queue API");
        System.setProperty("gan.spice.queue.installed", "optthread-flat-v1");
        return writer.toByteArray();
    }
}
